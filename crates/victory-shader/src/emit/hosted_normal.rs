//! The stand-in of the reflection tracer's normal blocks
//! (`splice::REFLECT_RAYS` 0x1dc8, 0x4968, 0x7554, 0x8bb4; the twin's
//! 0x1f0c, 0x35c8): the hit's geometric normal in world space, from the
//! committed hit's instance, geometry and primitive, through the geometry
//! record of the top level traced (`crate::georecord`, the root SRV
//! `t<SLOT_GEORECORD + j>`).
//!
//! On the console each block reads the hit triangle's three vertices from
//! its node (`global_load_dwordx3` at node + 12 times a slot from the
//! node's dword 15 and the table `0x43312210`), the bottom level's dword at
//! +60 and the instance node's matrix (+0, +16, +32). Here the record
//! gives where the title keeps the triangle's vertices and indices; they
//! are read from title memory through the directory of its host copies
//! (`emit::shader::SLOT_MEMORY`) and decoded as the title's builder
//! decodes them when it writes its nodes ([`fetch`], the shader form of
//! `crate::georecord::triangle`; a geometry with a transform through the
//! matrix the record holds for it, `crate::georecord::transformed`, in an
//! arithmetic of ours: the builder's is not decoded). The word and the matrix come from the
//! record too. Then the title's arithmetic ([`normal`]), operation for
//! operation in the title's order (the lowering's own forms: `v_mul_f32`,
//! `v_sub_f32` a float multiply and subtract, `v_mac_f32` and `v_mad_f32` a
//! multiply rounded then an add, `v_rsq_f32` `Rsqrt`):
//!
//! ```text
//! A, B, C = the input triangle's first, second, third vertices
//!           (the node's remaining, I and J slots)
//! if (word > 0xffffff) {                       // 0x1efc
//!     s = 1.0; if (word < 0) s = 2^(0xfe - byte - 127) per axis
//!                                              // 0x1f1c-0x1f4c
//!     A *= s; B *= s; C *= s                   // 0x1f5c-0x1f80
//! }
//! e1 = B - A, e2 = C - A; each times rsq of its length squared (y, x, z)
//! n = cross(e1', e2') (each component a multiply less a multiply),
//!     times rsq of its length squared (y, x, z)  // 0x1f8c-0x201c
//! if (word > 0xffffff && (o = word >> 24 & 63) != 0)
//!     n = (n . column 0, column 1, column 2) of the program's 3x3 table
//!         entry o (9 floats at table + 36 o)      // 0x2028-0x20d4
//! n = (n . row 0, row 1, row 2) of the instance's 3x4 matrix
//!     times (front face ? 1 : -1)               // 0x20fc-0x216c
//! ```
//!
//! What the record cannot give is said in `crate::georecord`: its word is
//! 0 (no console bottom level exists to read one from), so where the
//! console's builder turned a structure (the table's entries are rotations
//! by multiples of 22.5 degrees) the result may differ in rounding. Read here as the title's: the instance node's +0..+47 is the
//! instance desc's matrix as the title gave it (inferred: the walk's own
//! world-to-object is at +64..+108, and these rows turn an object-space
//! normal to world space).
//!
//! The reflection tracer's splice (`VICTORY_HOST_RT_REFLECT=rays-lane`,
//! `emit/hosted_reflect.rs`) runs it for the hits of loops 1, 2 and 5.

use super::{Bin, Cast, Lower, V, Why, pred};
use crate::emit::bitcode::Attr;
use crate::emit::shader::{GEORECORD_VIEWS, SLOT_GEORECORD, Shader};
use crate::georecord as gr;

/// What the stand-in reads: the record, title memory, the program's own
/// table, each a dword at a time.
pub(crate) trait Reads {
    /// The module and the block the stand-in is written in.
    fn at(&mut self) -> (&mut Shader, usize);
    /// The record's dword at byte `byte`.
    fn record(&mut self, byte: V) -> Result<V, Why>;
    /// Title memory's dword at the 4-byte aligned address `lo`, `hi`, read
    /// (and a missing page asked for) only where `guard` holds.
    fn title(&mut self, lo: V, hi: V, guard: V) -> Result<V, Why>;
    /// The program's code dword at byte `byte` (its constant table).
    fn table(&mut self, byte: V) -> Result<V, Why>;
}

/// A committed hit as a ray query gives it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub instance: V,
    pub geometry: V,
    pub primitive: V,
    /// An i1: the triangle's front face.
    pub front: V,
}

/// What [`fetch`] read: whether the record serves the hit (an i1), the
/// positions of its first, second and third vertices, the bottom level's
/// word and the instance's matrix (rows).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fetched {
    pub served: V,
    pub positions: [[V; 3]; 3],
    pub word: V,
    pub matrix: [V; 12],
}

/// Small helpers over a [`Reads`]'s module.
fn k(r: &mut dyn Reads, v: u32) -> V {
    r.at().0.m.i32(v)
}

fn bin(r: &mut dyn Reads, op: Bin, a: V, b: V) -> V {
    let (s, c) = r.at();
    s.m.bin(c, op, a, b)
}

fn cmp(r: &mut dyn Reads, p: u8, a: V, b: V) -> V {
    let (s, c) = r.at();
    s.m.cmp(c, p, a, b)
}

fn select(r: &mut dyn Reads, cond: V, t: V, f: V) -> V {
    let (s, c) = r.at();
    s.m.select(c, cond, t, f)
}

fn float(r: &mut dyn Reads, x: V) -> V {
    let (s, c) = r.at();
    let f = s.t.f32;
    s.m.cast(c, Cast::Bitcast, x, f)
}

fn and_k(r: &mut dyn Reads, a: V, mask: u32) -> V {
    let m = k(r, mask);
    bin(r, Bin::And, a, m)
}

fn shr_k(r: &mut dyn Reads, a: V, by: u32) -> V {
    let b = k(r, by);
    bin(r, Bin::LShr, a, b)
}

fn shl_k(r: &mut dyn Reads, a: V, by: u32) -> V {
    let b = k(r, by);
    bin(r, Bin::Shl, a, b)
}

fn add_k(r: &mut dyn Reads, a: V, n: u32) -> V {
    let b = k(r, n);
    bin(r, Bin::Add, a, b)
}

fn mul_k(r: &mut dyn Reads, a: V, n: u32) -> V {
    let b = k(r, n);
    bin(r, Bin::Mul, a, b)
}

fn eq_k(r: &mut dyn Reads, a: V, n: u32) -> V {
    let b = k(r, n);
    cmp(r, pred::EQ, a, b)
}

/// `lo`, `hi` plus the 32-bit `x`, carried.
fn add64(r: &mut dyn Reads, (lo, hi): (V, V), x: V) -> (V, V) {
    let sum = bin(r, Bin::Add, lo, x);
    let carry = cmp(r, pred::IULT, sum, lo);
    let (s, c) = r.at();
    let i32t = s.t.i32;
    let carry = s.m.cast(c, Cast::ZExt, carry, i32t);
    (sum, bin(r, Bin::Add, hi, carry))
}

/// The 16 bits at the 2-byte aligned address `at`: from its dword, by bit
/// 1 of the address (as the builder picks the half of a dword it loads).
fn half(r: &mut dyn Reads, (lo, hi): (V, V), guard: V) -> Result<V, Why> {
    let aligned = and_k(r, lo, !3);
    let d = r.title(aligned, hi, guard)?;
    let two = and_k(r, lo, 2);
    let by = shl_k(r, two, 3);
    let shifted = bin(r, Bin::LShr, d, by);
    Ok(and_k(r, shifted, 0xffff))
}

/// The hit's triangle through the record: `crate::georecord::triangle`,
/// every read made in every lane (each title read only where its format
/// needs it), the format's choice by selects.
pub(crate) fn fetch(r: &mut dyn Reads, hit: Hit) -> Result<Fetched, Why> {
    let at = k(r, 0);
    let magic = r.record(at)?;
    let at = k(r, gr::H_INSTANCES as u32);
    let count = r.record(at)?;
    let is_record = eq_k(r, magic, gr::MAGIC);
    let inside = cmp(r, pred::IULT, hit.instance, count);
    let ok = bin(r, Bin::And, is_record, inside);
    // The instance's entry (the header's place where there is none: in
    // bounds of any record, the zeros of none included).
    let entry = mul_k(r, hit.instance, gr::INSTANCE as u32);
    let entry = add_k(r, entry, gr::HEADER as u32);
    let zero = k(r, 0);
    let e = select(r, ok, entry, zero);
    let field = |r: &mut dyn Reads, base: V, at: usize| -> Result<V, Why> {
        let byte = add_k(r, base, at as u32);
        r.record(byte)
    };
    let table = field(r, e, gr::I_TABLE)?;
    let geometries = field(r, e, gr::I_COUNT)?;
    let word = field(r, e, gr::I_WORD)?;
    let mut matrix = [zero; 12];
    for (n, m) in matrix.iter_mut().enumerate() {
        let d = field(r, e, gr::I_MATRIX + 4 * n)?;
        *m = float(r, d);
    }
    let has_table = cmp(r, pred::NE, table, zero);
    let ok = bin(r, Bin::And, ok, has_table);
    let inside = cmp(r, pred::IULT, hit.geometry, geometries);
    let ok = bin(r, Bin::And, ok, inside);
    let entry = mul_k(r, hit.geometry, gr::GEOMETRY as u32);
    let entry = bin(r, Bin::Add, table, entry);
    let g = select(r, ok, entry, zero);
    let vb = (field(r, g, gr::G_VERTICES)?, field(r, g, gr::G_VERTICES + 4)?);
    let ib = (field(r, g, gr::G_INDICES)?, field(r, g, gr::G_INDICES + 4)?);
    let formats = field(r, g, gr::G_FORMATS)?;
    let stride_word = field(r, g, gr::G_STRIDE)?;
    let why = field(r, g, gr::G_WHY)?;
    let readable = eq_k(r, why, 0);
    let served = bin(r, Bin::And, ok, readable);
    let vertex_format = and_k(r, formats, 0xff);
    let index_format = shr_k(r, formats, 8);
    let index_format = and_k(r, index_format, 0xff);
    let winding = and_k(r, stride_word, gr::WINDING);
    let winding = cmp(r, pred::NE, winding, zero);
    let stride = and_k(r, stride_word, 0x7fff);

    // The indices.
    let is = |r: &mut dyn Reads, f: u32| eq_k(r, index_format, f);
    let (r16, r32, meshlets) = (is(r, gr::R16_UINT), is(r, gr::R32_UINT), is(r, gr::MESHLETS));
    let indexed = {
        let a = bin(r, Bin::Or, r16, r32);
        bin(r, Bin::Or, a, meshlets)
    };
    let g53 = bin(r, Bin::And, served, meshlets);
    let read = |r: &mut dyn Reads, at: (V, V), guard: V| r.title(at.0, at.1, guard);
    let h0 = read(r, ib, g53)?;
    let four = k(r, 4);
    let ib4 = add64(r, ib, four);
    let h1 = read(r, ib4, g53)?;
    let groups = and_k(r, h0, 0x1ffff);
    let groups = shl_k(r, groups, 4);
    let tri_base = add_k(r, groups, 12);
    let words = shl_k(r, h1, 2);
    let idx_base = bin(r, Bin::Add, tri_base, words);
    let word_at = shl_k(r, hit.primitive, 2);
    let word_at = bin(r, Bin::Add, tri_base, word_at);
    let word_at = add64(r, ib, word_at);
    let w = read(r, word_at, g53)?;
    let group = shr_k(r, w, 21);
    let record_at = shl_k(r, group, 4);
    let record_at = add_k(r, record_at, 12);
    let r0_at = add64(r, ib, record_at);
    let r0 = read(r, r0_at, g53)?;
    let record_at = add_k(r, record_at, 4);
    let r1_at = add64(r, ib, record_at);
    let r1 = read(r, r1_at, g53)?;
    let low = and_k(r, r1, 0xffff);
    let high = shr_k(r, r0, 14);
    let high = and_k(r, high, 1);
    let high = shl_k(r, high, 16);
    let base = bin(r, Bin::Or, low, high);
    let locals = [0, 7, 14].map(|by| {
        let l = shr_k(r, w, by);
        and_k(r, l, 0x7f)
    });
    let swapped = [locals[2], locals[1], locals[0]];
    let three_k = mul_k(r, hit.primitive, 3);
    let gi = bin(r, Bin::And, served, indexed);
    let mut indices = [zero; 3];
    for (j, index) in indices.iter_mut().enumerate() {
        let n = add_k(r, three_k, j as u32);
        // The byte of the index from the buffer's start, by format.
        let local = select(r, winding, swapped[j], locals[j]);
        let at53 = bin(r, Bin::Add, base, local);
        let at53 = shl_k(r, at53, 1);
        let at53 = bin(r, Bin::Add, idx_base, at53);
        let at16 = shl_k(r, n, 1);
        let at32 = shl_k(r, n, 2);
        let at = select(r, meshlets, at53, at16);
        let at = select(r, r32, at32, at);
        let at = add64(r, ib, at);
        let halfword = half(r, at, gi)?;
        let aligned = and_k(r, at.0, !3);
        let g32 = bin(r, Bin::And, gi, r32);
        let whole = r.title(aligned, at.1, g32)?;
        let value = select(r, r32, whole, halfword);
        *index = select(r, indexed, value, n);
    }

    // The vertices.
    let quantized = eq_k(r, vertex_format, gr::QUANTIZED);
    let floats = eq_k(r, vertex_format, gr::R32G32B32_FLOAT);
    let g16 = bin(r, Bin::And, served, quantized);
    let g6 = bin(r, Bin::And, served, floats);
    let below = k(r, (gr::BLOCK as u32).wrapping_neg());
    let block_at = {
        let (lo, hi) = vb;
        let lo2 = bin(r, Bin::Add, lo, below);
        let block_len = k(r, gr::BLOCK as u32);
        let borrow = cmp(r, pred::IULT, lo, block_len);
        let (s, c) = r.at();
        let i32t = s.t.i32;
        let borrow = s.m.cast(c, Cast::ZExt, borrow, i32t);
        (lo2, bin(r, Bin::Sub, hi, borrow))
    };
    let mut block = [zero; 7];
    for (n, b) in block.iter_mut().enumerate() {
        let off = k(r, 4 * n as u32);
        let at = add64(r, block_at, off);
        *b = read(r, at, g16)?;
    }
    let mut positions = [[zero; 3]; 3];
    for (p, &i) in positions.iter_mut().zip(&indices) {
        let off = bin(r, Bin::Mul, i, stride);
        let at = add64(r, vb, off);
        let d0 = read(r, at, served)?;
        let at4 = add64(r, at, four);
        let d1 = read(r, at4, served)?;
        let eight = k(r, 8);
        let at8 = add64(r, at, eight);
        let d2 = read(r, at8, g6)?;
        let q = decode(r, block, d0, d1);
        let raw = [d0, d1, d2].map(|d| float(r, d));
        for c in 0..3 {
            p[c] = select(r, quantized, q[c], raw[c]);
        }
    }
    // A geometry with a transform: its positions through the matrix the
    // record holds, `crate::georecord::transformed` (read in every lane,
    // chosen by a select: in bounds of any record bound, 256 bytes of
    // zeros included).
    let transformed = and_k(r, formats, gr::TRANSFORMED);
    let transformed = cmp(r, pred::NE, transformed, zero);
    let mut rows = [zero; 12];
    for (n, m) in rows.iter_mut().enumerate() {
        let d = field(r, g, gr::G_TRANSFORM + 4 * n)?;
        *m = float(r, d);
    }
    for p in positions.iter_mut() {
        let mut moved = [zero; 3];
        for (row, out) in moved.iter_mut().enumerate() {
            let m = &rows[4 * row..4 * row + 4];
            let x = fmul(r, m[0], p[0]);
            let y = fmul(r, m[1], p[1]);
            let xy = bin(r, Bin::Add, x, y);
            let z = fmul(r, m[2], p[2]);
            let xyz = bin(r, Bin::Add, xy, z);
            *out = bin(r, Bin::Add, xyz, m[3]);
        }
        for c in 0..3 {
            p[c] = select(r, transformed, moved[c], p[c]);
        }
    }
    Ok(Fetched { served, positions, word, matrix })
}

/// Format 16's position from its block's dwords (offsets, mode, scales)
/// and the vertex's two dwords: `crate::georecord::quantized`, the
/// builder's multiply rounded before its add.
fn decode(r: &mut dyn Reads, block: [V; 7], d0: V, d1: V) -> [V; 3] {
    let c = shr_k(r, d0, 8);
    let b_low = and_k(r, d0, 0xff);
    let b_high = and_k(r, d1, 0xffff);
    let b_high = shl_k(r, b_high, 8);
    let b = bin(r, Bin::Or, b_low, b_high);
    let a = shr_k(r, d1, 16);
    let mut out = [c, b, a];
    for (n, q) in out.iter_mut().enumerate() {
        let (s, blk) = r.at();
        let f32t = s.t.f32;
        let qf = s.m.cast(blk, Cast::UiToFp, *q, f32t);
        let scale = float(r, block[4 + n]);
        let offset = float(r, block[n]);
        let scaled = bin(r, Bin::Mul, scale, qf);
        *q = bin(r, Bin::Add, scaled, offset);
    }
    let [c0, c1, c2] = out;
    let mode = block[3];
    let m0 = eq_k(r, mode, 0);
    let m1 = eq_k(r, mode, 1);
    // mode 0: (c2, c1, c0); 1: (c1, c2, c0); else (c0, c1, c2).
    let x = select(r, m1, c1, c0);
    let x = select(r, m0, c2, x);
    let y = select(r, m1, c2, c1);
    let z = select(r, m0, c0, c2);
    let z = select(r, m1, c0, z);
    [x, y, z]
}

fn fmul(r: &mut dyn Reads, a: V, b: V) -> V {
    bin(r, Bin::Mul, a, b)
}

fn fsub(r: &mut dyn Reads, a: V, b: V) -> V {
    bin(r, Bin::Sub, a, b)
}

/// `v_mac_f32 d, a, b`: `a * b` rounded, then plus `d`.
fn mac(r: &mut dyn Reads, d: V, a: V, b: V) -> V {
    let p = fmul(r, a, b);
    bin(r, Bin::Add, p, d)
}

fn rsq(r: &mut dyn Reads, x: V) -> V {
    let (s, c) = r.at();
    let f32t = s.t.f32;
    s.op(c, "unary.f32", Attr::ReadNone, f32t, 25, &[x])
}

/// The title's arithmetic of a normal block on the fetched triangle, the
/// orientation table at the code byte `table` (the block's own:
/// `s_getpc_b64` + its literal), `front` the hit's face (an i1).
pub(crate) fn normal(r: &mut dyn Reads, f: &Fetched, table: u32, front: V) -> Result<[V; 3], Why> {
    let word = f.word;
    let big = k(r, 0x00ff_ffff);
    // 0x1efc: `v_cmp_lt_u32 vcc, 0xffffff, word`.
    let marked = cmp(r, pred::IUGT, word, big);
    // 0x1f1c: `v_cmpx_gt_i32 exec, 0, word` (bit 31).
    let zero = k(r, 0);
    let scaled = cmp(r, pred::SLT, word, zero);
    let low = and_k(r, word, 0x00ff_ffff);
    let e = {
        let top = k(r, 0x00fe_fefe);
        bin(r, Bin::Sub, top, low)
    };
    let one = k(r, 1.0f32.to_bits());
    let scale = [23, 15, 7].map(|by| {
        let s = shl_k(r, e, by);
        let s = and_k(r, s, 0x7f80_0000);
        select(r, scaled, s, one)
    });
    let scale = scale.map(|s| float(r, s));
    let mut p = f.positions;
    for v in p.iter_mut() {
        for c in 0..3 {
            let m = fmul(r, v[c], scale[c]);
            v[c] = select(r, marked, m, v[c]);
        }
    }
    let [a, b, cc] = p;
    // 0x1f8c-0x1fbc, in the title's order.
    let e1y = fsub(r, b[1], a[1]);
    let e2y = fsub(r, cc[1], a[1]);
    let e1x = fsub(r, b[0], a[0]);
    let e2x = fsub(r, cc[0], a[0]);
    let e1z = fsub(r, b[2], a[2]);
    let l1 = fmul(r, e1y, e1y);
    let l2 = fmul(r, e2y, e2y);
    let e2z = fsub(r, cc[2], a[2]);
    let l1 = mac(r, l1, e1x, e1x);
    let l2 = mac(r, l2, e2x, e2x);
    let l1 = mac(r, l1, e1z, e1z);
    let l2 = mac(r, l2, e2z, e2z);
    let r1 = rsq(r, l1);
    let r2 = rsq(r, l2);
    let n1x = fmul(r, e1x, r1);
    let n1z = fmul(r, e1z, r1);
    let n1y = fmul(r, e1y, r1);
    let n2z = fmul(r, e2z, r2);
    let n2y = fmul(r, e2y, r2);
    let n2x = fmul(r, e2x, r2);
    // 0x1fe0-0x201c: `v_mad_f32 d, a, b, -c` is a * b rounded, less c.
    let t40 = fmul(r, n1x, n2z);
    let t38 = fmul(r, n1z, n2y);
    let p39 = fmul(r, n1z, n2x);
    let cy = fsub(r, p39, t40);
    let t34 = fmul(r, n1y, n2x);
    let p25 = fmul(r, n1y, n2z);
    let cx = fsub(r, p25, t38);
    let q = fmul(r, cy, cy);
    let p37 = fmul(r, n1x, n2y);
    let cz = fsub(r, p37, t34);
    let q = mac(r, q, cx, cx);
    let q = mac(r, q, cz, cz);
    let rq = rsq(r, q);
    let nx = fmul(r, rq, cx);
    let ny = fmul(r, rq, cy);
    let nz = fmul(r, rq, cz);
    // 0x2028-0x20d4: the orientation's entry, column by column.
    let o = shr_k(r, word, 24);
    let o = and_k(r, o, 63);
    let turned = cmp(r, pred::NE, o, zero);
    let turned = bin(r, Bin::And, marked, turned);
    let at = mul_k(r, o, 36);
    let at = add_k(r, at, table);
    let mut m = [zero; 9];
    for (n, x) in m.iter_mut().enumerate() {
        let byte = add_k(r, at, 4 * n as u32);
        let d = r.table(byte)?;
        *x = float(r, d);
    }
    let column = |r: &mut dyn Reads, c: usize| {
        let t = fmul(r, nx, m[c]);
        let t = mac(r, t, m[3 + c], ny);
        mac(r, t, m[6 + c], nz)
    };
    let (tx, ty, tz) = (column(r, 0), column(r, 1), column(r, 2));
    let nx = select(r, turned, tx, nx);
    let ny = select(r, turned, ty, ny);
    let nz = select(r, turned, tz, nz);
    // 0x20fc-0x216c: the instance's rows, then the face's sign.
    let row = |r: &mut dyn Reads, k: usize| {
        let t = fmul(r, nx, f.matrix[4 * k]);
        let t = mac(r, t, f.matrix[4 * k + 1], ny);
        mac(r, t, f.matrix[4 * k + 2], nz)
    };
    let (wx, wy, wz) = (row(r, 0), row(r, 1), row(r, 2));
    let plus = k(r, 1.0f32.to_bits());
    let minus = k(r, (-1.0f32).to_bits());
    let sign = select(r, front, plus, minus);
    let sign = float(r, sign);
    Ok([fmul(r, sign, wx), fmul(r, sign, wy), fmul(r, sign, wz)])
}

/// [`Reads`] of the lowering: the record of view `view`'s top level, title
/// memory through its directory, the program's code.
struct Lowered<'l, 'a> {
    l: &'l mut Lower<'a>,
    view: u8,
}

impl Reads for Lowered<'_, '_> {
    fn at(&mut self) -> (&mut Shader, usize) {
        let c = self.l.cur;
        (&mut self.l.s, c)
    }

    fn record(&mut self, byte: V) -> Result<V, Why> {
        let slot = SLOT_GEORECORD + (self.view - GEORECORD_VIEWS.start);
        let h = self.l.s.root_srv_handle(slot);
        let x = self.l.raw_load(h, byte, 1)[0];
        Ok(self.l.as_int(x))
    }

    fn title(&mut self, lo: V, hi: V, guard: V) -> Result<V, Why> {
        let (h, byte) = self.l.memory(lo, hi, Some(guard));
        let x = self.l.raw_load(h, byte, 1)[0];
        Ok(self.l.as_int(x))
    }

    fn table(&mut self, byte: V) -> Result<V, Why> {
        self.l.code_dword(byte)
    }
}

impl<'a> Lower<'a> {
    /// The reflection tracer's hit normal for a committed hit on the top
    /// level of view `view` (one of `GEORECORD_VIEWS`), its normal block's
    /// table at code byte `table`: whether the record served the hit, and
    /// the normal (world space, the face's sign in).
    pub(super) fn reflect_normal(&mut self, view: u8, table: u32, hit: Hit) -> Result<(V, [V; 3]), Why> {
        if !GEORECORD_VIEWS.contains(&view) {
            return Err("a normal for a view with no geometry record");
        }
        let mut r = Lowered { l: self, view };
        let f = fetch(&mut r, hit)?;
        let n = normal(&mut r, &f, table, hit.front)?;
        Ok((f.served, n))
    }
}
