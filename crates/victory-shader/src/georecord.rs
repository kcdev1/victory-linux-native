//! The geometry record of a host top level (`VICTORY_HOST_RT_GEORECORD=1`,
//! off unless set): what a shader given a committed ray query hit
//! (instance index, geometry index, primitive index) needs to read the hit
//! triangle's three positions as the console's walk reads them from its
//! triangle node, and the instance's matrix. The host writes one for each
//! of its top levels (`victory-gpu`'s `host_rt`) and binds it beside the
//! top level as the root SRV `t<SLOT_GEORECORD + j>`
//! (`emit::shader::SLOT_GEORECORD`); the stand-in of the reflection
//! tracer's normal blocks reads it (`emit/hosted_normal.rs`).
//!
//! The record holds no positions: it holds where the title keeps them.
//! Positions and indices are read from title memory by address, through
//! the directory of the host's copies of it that every program walking the
//! title's structures reads already (`emit::shader::SLOT_MEMORY`), and
//! decoded as the title's builder (`XboxBvhBuilder.dll`, program @0x802d0)
//! decodes them when it writes its triangle nodes: vertex format 6
//! (R32G32B32_FLOAT) as it is, format 16 (24:24:16 bits and the 32-byte
//! block before the buffer) with the builder's unfused multiply-add, index
//! formats 57 (R16), 42 (R32), 53 (the meshlet layout, with the stride's
//! winding bit) and none. So a position is bit for bit what the builder
//! read; [`triangle`] is the decode on the CPU, which the shader's is
//! written after, step for step.
//!
//! Layout, little-endian dwords (all offsets in bytes):
//!
//! | at | what |
//! |---|---|
//! | 0 | [`MAGIC`], instance count `n`, geometry entries, the record's bytes |
//! | 16 + 64 i | instance `i` (InstanceIndex): its geometry table's offset (0: none) and entries, the bottom level's word, why it has no table, then its 3x4 matrix (12 floats, rows, as the title's instance desc) |
//! | table + 80 g | geometry `g` (GeometryIndex): vertex buffer (u64 title address), index buffer (u64), vertex format `| index format << 8 | transformed << 16`, stride `| winding << 15`, vertex count, why its positions cannot be read (0: they can); then its transform's 3x4 matrix (12 floats, rows) where `transformed` |
//!
//! A geometry with a transform (the D3D12 build input's `Transform3x4`, a
//! title address of 48 bytes) gets the matrix the host read there for its
//! build, and its positions are given transformed ([`transformed`]): each
//! row's three products rounded, summed left to right, then its fourth
//! column added. The console's builder applies the transform when it
//! writes its triangle nodes in an arithmetic not decoded, so a
//! transformed position may differ from the console's in its last bits.
//! A transform the host could not read on the CPU leaves the geometry
//! unserved ([`WHY_TRANSFORM`]).
//!
//! The bottom level's word is the console structure's dword at +60, which
//! the title's normal code reads: bits 0-23 three exponent bytes, bit 31
//! "scaled", bits 24-29 an orientation (an entry of the program's own
//! 3x3 table). The title's builder writes it when it builds its bottom
//! level on the card; the hook (`victory-hle`'s `bvh_hook`) sees only the
//! D3D12 inputs, and with host structures on the builder's dispatches are
//! dropped (`VICTORY_BVH_BUILDER` off), so no console bottom level, and
//! no such word, exists in title memory. The record gives the word that
//! describes the positions it serves, as the builder read them before any
//! scale or turn of its own: 0 (bits 24-31 clear: the title's code then
//! neither scales nor turns). Equal to the console's normal where the
//! console's structure was not turned (orientation 0) and its scales are
//! powers of two that leave every coordinate exact (the title's multiply
//! by `2^(127 - e)` gives them back): its vertices are then these, after
//! the same multiply. Where the console's builder turned a structure, its
//! cross product is of turned edges and the result may differ in rounding:
//! the program's table entries 1-63 are true rotations, not permutations
//! (entry 1 turns 22.5 degrees about x: 0.9238795, 0.38268343), so turned
//! vertices are rounded ones (`emit/hosted_normal_tests.rs` prints them).
//! Which structures the builder turns, and how it rounds, is in its own
//! programs, not decoded.

/// "GRE2": the layout whose geometry entries are 80 bytes with their
/// transform (0x4345_5247, "GREC", was the 32-byte one). A record of
/// another layout is none to the shader (`emit/hosted_normal.rs` compares
/// it), and the reflection tracer's cache key holds the layout
/// (`victory-gpu`'s `shader_cache::GEORECORD_LAYOUT`).
pub const MAGIC: u32 = 0x3245_5247;
/// Bytes of the header, of an instance's entry and of a geometry's.
pub const HEADER: usize = 16;
pub const INSTANCE: usize = 64;
pub const GEOMETRY: usize = 80;

/// Header fields.
pub const H_INSTANCES: usize = 4;
pub const H_GEOMETRIES: usize = 8;
pub const H_BYTES: usize = 12;
/// Instance entry fields.
pub const I_TABLE: usize = 0;
pub const I_COUNT: usize = 4;
pub const I_WORD: usize = 8;
pub const I_WHY: usize = 12;
pub const I_MATRIX: usize = 16;
/// Geometry entry fields.
pub const G_VERTICES: usize = 0;
pub const G_INDICES: usize = 8;
pub const G_FORMATS: usize = 16;
pub const G_STRIDE: usize = 20;
pub const G_COUNT: usize = 24;
pub const G_WHY: usize = 28;
pub const G_TRANSFORM: usize = 32;

/// DXGI formats the record's geometries hold (as the host builds them).
pub const R32G32B32_FLOAT: u32 = 6;
pub const QUANTIZED: u32 = 16;
pub const R16_UINT: u32 = 57;
pub const R32_UINT: u32 = 42;
pub const MESHLETS: u32 = 53;
/// The decode block of format 16, before the vertex buffer.
pub const BLOCK: u64 = 0x20;
/// The stride's winding bit (meshlet indices 0 and 2 swap).
pub const WINDING: u32 = 1 << 15;
/// The formats' bit of a geometry whose positions are given through its
/// transform ([`G_TRANSFORM`]).
pub const TRANSFORMED: u32 = 1 << 16;

/// Why a geometry's positions cannot be read through its record
/// ([`G_WHY`]; 0: they can), in the order of the host line's counts.
pub const WHY_TRANSFORM: u32 = 1;
pub const WHY_DIRECTORY: u32 = 2;
pub const WHY_ALIGN: u32 = 3;
pub const WHY_FORMAT: u32 = 4;
pub const WHYS: [&str; 4] = ["transform", "past-directory", "align", "format"];
/// Why an instance has no geometry table ([`I_WHY`]): no host bottom level
/// (inactive, unknown or masked out by the host).
pub const WHY_NO_BOTTOM: u32 = 1;

/// Title addresses the directory of title memory reaches: below the last
/// of its 64 KiB pages, which is never filled
/// (`emit::shader::MEMORY_PAGES`).
pub const DIRECTORY_END: u64 = ((crate::emit::MEMORY_PAGES as u64) - 1) << 16;

/// `(name, value)` of each constant named.
macro_rules! named {
    ($($name:ident),* $(,)?) => { [$((stringify!($name), $name as u64)),*] };
}

/// Every number of this layout, by name: the shader's code compiles them
/// in (`emit/hosted_normal.rs` reads the record through them), so the
/// reflection tracer's cache key holds them all (`victory-gpu`'s
/// `shader_cache`). A test fails if a number of this module, or one the
/// emitted code names, is not here.
pub const LAYOUT: [(&str, u64); 33] = named![
    MAGIC,
    HEADER,
    INSTANCE,
    GEOMETRY,
    H_INSTANCES,
    H_GEOMETRIES,
    H_BYTES,
    I_TABLE,
    I_COUNT,
    I_WORD,
    I_WHY,
    I_MATRIX,
    G_VERTICES,
    G_INDICES,
    G_FORMATS,
    G_STRIDE,
    G_COUNT,
    G_WHY,
    G_TRANSFORM,
    R32G32B32_FLOAT,
    QUANTIZED,
    R16_UINT,
    R32_UINT,
    MESHLETS,
    BLOCK,
    WINDING,
    TRANSFORMED,
    WHY_TRANSFORM,
    WHY_DIRECTORY,
    WHY_ALIGN,
    WHY_FORMAT,
    WHY_NO_BOTTOM,
    DIRECTORY_END,
];

/// A geometry as the record holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    pub vertices: u64,
    pub indices: u64,
    pub vertex_format: u32,
    pub index_format: u32,
    /// The title's stride, bits 0-14 (its bit 15 is `winding`).
    pub stride: u32,
    pub winding: bool,
    pub vertex_count: u32,
    /// 0, or why its positions cannot be read (`WHY_*`).
    pub why: u32,
    /// Its transform's matrix (12 floats' bits, rows), where it has one the
    /// record serves.
    pub transform: Option<[u32; 12]>,
}

impl Geometry {
    /// A title geometry the host built (triangles), and why the record
    /// cannot serve it, if so: a transform (at the title address
    /// `transform`, 0: none) whose matrix is not given ([`Geometry::of_with`]
    /// gives it), memory past the directory, an address the shader's dword
    /// reads cannot take.
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        vertices: u64,
        indices: u64,
        vertex_format: u32,
        index_format: u32,
        raw_stride: u64,
        vertex_count: u32,
        index_count: u32,
        transform: u64,
    ) -> Geometry {
        Self::of_with(vertices, indices, vertex_format, index_format, raw_stride, vertex_count, index_count, transform, None)
    }

    /// [`Geometry::of`] with the matrix of its transform as the host read
    /// it for the build (`matrix`, rows; `None`: not read): a geometry with
    /// a transform is served through it.
    #[allow(clippy::too_many_arguments)]
    pub fn of_with(
        vertices: u64,
        indices: u64,
        vertex_format: u32,
        index_format: u32,
        raw_stride: u64,
        vertex_count: u32,
        index_count: u32,
        transform: u64,
        matrix: Option<[f32; 12]>,
    ) -> Geometry {
        let stride = (raw_stride & 0x7fff) as u32;
        let winding = raw_stride & 0x8000 != 0;
        let transform = (transform != 0).then(|| matrix.map(|m| m.map(f32::to_bits)));
        let mut g = Geometry {
            vertices,
            indices,
            vertex_format,
            index_format,
            stride,
            winding,
            vertex_count,
            why: 0,
            transform: transform.flatten(),
        };
        let last = u64::from(vertex_count.max(1) - 1) * u64::from(stride);
        let (vertex_start, vertex_end) = match vertex_format {
            R32G32B32_FLOAT => (vertices, vertices + last + 12),
            QUANTIZED => (vertices.saturating_sub(BLOCK), vertices + last + 8),
            _ => (0, 0),
        };
        // (a meshlet buffer's end is known only once its header is read:
        // taken as 16 MiB past its start)
        let index_end = match index_format {
            0 => 0,
            R16_UINT => indices + 2 * u64::from(index_count),
            R32_UINT => indices + 4 * u64::from(index_count),
            _ => indices.saturating_add(1 << 24),
        };
        g.why = if transform == Some(None) {
            WHY_TRANSFORM
        } else if !matches!(vertex_format, R32G32B32_FLOAT | QUANTIZED)
            || !matches!(index_format, 0 | R16_UINT | R32_UINT | MESHLETS)
        {
            WHY_FORMAT
        } else if vertex_end > DIRECTORY_END || index_end > DIRECTORY_END {
            WHY_DIRECTORY
        } else if !vertex_start.is_multiple_of(4)
            || !stride.is_multiple_of(4)
            || match index_format {
                R16_UINT => !indices.is_multiple_of(2),
                R32_UINT | MESHLETS => !indices.is_multiple_of(4),
                _ => false,
            }
        {
            WHY_ALIGN
        } else {
            0
        };
        g
    }
}

/// An instance as the record holds it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Instance<'a> {
    /// Its bottom level's geometries, in GeometryIndex order (`None`: it
    /// has no host bottom level), and a key naming that bottom level (one
    /// table per key in a record).
    pub geometries: Option<(&'a [Geometry], u64)>,
    pub word: u32,
    /// The instance desc's 3x4 transform, rows.
    pub matrix: [f32; 12],
}

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The record of `instances` (in InstanceIndex order).
pub fn build(instances: &[Instance]) -> Vec<u8> {
    let mut tables: Vec<(u64, usize, &[Geometry])> = Vec::new();
    let mut at = HEADER + INSTANCE * instances.len();
    let mut places = Vec::with_capacity(instances.len());
    for i in instances {
        places.push(i.geometries.map(|(g, key)| match tables.iter().find(|t| t.0 == key) {
            Some(t) => t.1,
            None => {
                tables.push((key, at, g));
                at += GEOMETRY * g.len();
                at - GEOMETRY * g.len()
            }
        }));
    }
    let mut out = vec![0u8; at];
    put(&mut out, 0, MAGIC);
    put(&mut out, H_INSTANCES, instances.len() as u32);
    put(&mut out, H_GEOMETRIES, tables.iter().map(|t| t.2.len() as u32).sum());
    put(&mut out, H_BYTES, at as u32);
    for (k, (i, place)) in instances.iter().zip(places).enumerate() {
        let e = HEADER + INSTANCE * k;
        match (i.geometries, place) {
            (Some((g, _)), Some(place)) if !g.is_empty() => {
                put(&mut out, e + I_TABLE, place as u32);
                put(&mut out, e + I_COUNT, g.len() as u32);
            }
            _ => put(&mut out, e + I_WHY, WHY_NO_BOTTOM),
        }
        put(&mut out, e + I_WORD, i.word);
        for (n, m) in i.matrix.iter().enumerate() {
            put(&mut out, e + I_MATRIX + 4 * n, m.to_bits());
        }
    }
    for (_, place, geometries) in &tables {
        for (n, g) in geometries.iter().enumerate() {
            put_geometry(&mut out, place + GEOMETRY * n, g);
        }
    }
    out
}

/// The geometry entry of `g` at `e` in a record (its [`GEOMETRY`] bytes
/// written whole): as [`build`] writes it, and as the host writes one
/// again whose transform changed before its build's submission.
pub fn put_geometry(out: &mut [u8], e: usize, g: &Geometry) {
    out[e..e + GEOMETRY].fill(0);
    put(out, e + G_VERTICES, g.vertices as u32);
    put(out, e + G_VERTICES + 4, (g.vertices >> 32) as u32);
    put(out, e + G_INDICES, g.indices as u32);
    put(out, e + G_INDICES + 4, (g.indices >> 32) as u32);
    let transformed = if g.transform.is_some() { TRANSFORMED } else { 0 };
    put(out, e + G_FORMATS, g.vertex_format | g.index_format << 8 | transformed);
    put(out, e + G_STRIDE, g.stride | if g.winding { WINDING } else { 0 });
    put(out, e + G_COUNT, g.vertex_count);
    put(out, e + G_WHY, g.why);
    for (n, m) in g.transform.iter().flatten().enumerate() {
        put(out, e + G_TRANSFORM + 4 * n, *m);
    }
}

/// What [`triangle`] gives: the hit triangle's positions in the input
/// triangle's order (its first, second and third vertices: the console's
/// node keeps the second where barycentric I weighs, the third where J
/// does, `crate::bvh`), the bottom level's word and the instance's matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub positions: [[f32; 3]; 3],
    pub word: u32,
    pub matrix: [f32; 12],
}

/// Why [`triangle`] gave none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// Not a record, or the instance past its count.
    Record,
    /// The instance has no table (`I_WHY`), or the geometry is past it.
    Instance(u32),
    Geometry,
    /// The geometry's positions cannot be read (`G_WHY`).
    Unreadable(u32),
    /// Title memory not there.
    Memory,
}

/// The position `p` through the 3x4 matrix `m` (rows): per row its three
/// products, each rounded, summed left to right, then its fourth column
/// added (the shader's stand-in does the same operations in that order).
pub fn transformed(m: [f32; 12], p: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|r| {
        let row = &m[4 * r..4 * r + 4];
        let xy = row[0] * p[0] + row[1] * p[1];
        (xy + row[2] * p[2]) + row[3]
    })
}

/// Format 16's position of the vertex `d0`, `d1` with the block's dwords
/// `block` (offsets, mode, scales): the builder's decode (program @0x802d0,
/// 0x4a0-0x528), its multiply-add unfused.
pub fn quantized(block: [u32; 7], d0: u32, d1: u32) -> [f32; 3] {
    let f = |i: usize| f32::from_bits(block[i]);
    let c = d0 >> 8;
    let b = (d0 & 0xff) | (d1 & 0xffff) << 8;
    let a = d1 >> 16;
    let at = |scale: f32, q: u32, offset: f32| {
        let scaled = scale * q as f32;
        scaled + offset
    };
    let (c0, c1, c2) = (at(f(4), c, f(0)), at(f(5), b, f(1)), at(f(6), a, f(2)));
    match block[3] {
        0 => [c2, c1, c0],
        1 => [c1, c2, c0],
        _ => [c0, c1, c2],
    }
}

/// The triangle `primitive` of geometry `geometry` of instance `instance`
/// through `record`, title memory read a dword at a time at 4-byte aligned
/// addresses (`read`; `None`: not there). The shader's stand-in reads the
/// same dwords and does the same arithmetic.
pub fn triangle(
    record: &[u8],
    read: &mut dyn FnMut(u64) -> Option<u32>,
    instance: u32,
    geometry: u32,
    primitive: u32,
) -> Result<Triangle, Miss> {
    if get(record, 0) != Some(MAGIC) || instance >= get(record, H_INSTANCES).ok_or(Miss::Record)? {
        return Err(Miss::Record);
    }
    let e = HEADER + INSTANCE * instance as usize;
    let field = |at: usize| get(record, at).ok_or(Miss::Record);
    let (table, count, word, why) = (field(e + I_TABLE)?, field(e + I_COUNT)?, field(e + I_WORD)?, field(e + I_WHY)?);
    let mut matrix = [0.0; 12];
    for (n, m) in matrix.iter_mut().enumerate() {
        *m = f32::from_bits(field(e + I_MATRIX + 4 * n)?);
    }
    if table == 0 {
        return Err(Miss::Instance(why));
    }
    if geometry >= count {
        return Err(Miss::Geometry);
    }
    let g = table as usize + GEOMETRY * geometry as usize;
    let wide = |at: usize| -> Result<u64, Miss> { Ok(u64::from(field(at)?) | u64::from(field(at + 4)?) << 32) };
    let (vb, ib) = (wide(g + G_VERTICES)?, wide(g + G_INDICES)?);
    let (formats, stride, why) = (field(g + G_FORMATS)?, field(g + G_STRIDE)?, field(g + G_WHY)?);
    if why != 0 {
        return Err(Miss::Unreadable(why));
    }
    let (vertex_format, index_format) = (formats & 0xff, formats >> 8 & 0xff);
    let transform = if formats & TRANSFORMED != 0 {
        let mut m = [0.0; 12];
        for (n, v) in m.iter_mut().enumerate() {
            *v = f32::from_bits(field(g + G_TRANSFORM + 4 * n)?);
        }
        Some(m)
    } else {
        None
    };
    let (winding, stride) = (stride & WINDING != 0, u64::from(stride & 0x7fff));
    let mut dword = |at: u64| read(at).ok_or(Miss::Memory);
    let mut half = |at: u64| -> Result<u32, Miss> { Ok(dword(at & !3)? >> ((at & 2) * 8) & 0xffff) };
    let k = u64::from(primitive);
    let indices: [u32; 3] = match index_format {
        R16_UINT => [0, 1, 2].map(|j| half(ib + 2 * (3 * k + j))).into_iter().collect::<Result<Vec<_>, _>>()?.try_into().unwrap(),
        R32_UINT => [0, 1, 2].map(|j| read(ib + 4 * (3 * k + j)).ok_or(Miss::Memory)).into_iter().collect::<Result<Vec<_>, _>>()?.try_into().unwrap(),
        MESHLETS => {
            let mut dword = |at: u64| read(at).ok_or(Miss::Memory);
            let (h0, h1) = (dword(ib)?, dword(ib + 4)?);
            let tri_base = 12 + 16 * u64::from(h0 & 0x1ffff);
            let idx_base = tri_base + 4 * u64::from(h1);
            let w = dword(ib + tri_base + 4 * k)?;
            let group = u64::from(w >> 21);
            let (r0, r1) = (dword(ib + 12 + 16 * group)?, dword(ib + 12 + 16 * group + 4)?);
            let base = u64::from((r1 & 0xffff) | ((r0 >> 14) & 1) << 16);
            let locals = [w & 0x7f, (w >> 7) & 0x7f, (w >> 14) & 0x7f];
            let locals = if winding { [locals[2], locals[1], locals[0]] } else { locals };
            let mut out = [0; 3];
            for (o, l) in out.iter_mut().zip(locals) {
                let at = ib + idx_base + 2 * (base + u64::from(l));
                *o = read(at & !3).ok_or(Miss::Memory)? >> ((at & 2) * 8) & 0xffff;
            }
            out
        }
        _ => [0, 1, 2].map(|j| (3 * k + j) as u32),
    };
    let mut positions = [[0.0; 3]; 3];
    let mut dword = |at: u64| read(at).ok_or(Miss::Memory);
    let block = if vertex_format == QUANTIZED {
        let mut b = [0; 7];
        for (n, d) in b.iter_mut().enumerate() {
            *d = dword(vb - BLOCK + 4 * n as u64)?;
        }
        Some(b)
    } else {
        None
    };
    for (p, &i) in positions.iter_mut().zip(&indices) {
        let at = vb + u64::from(i) * stride;
        *p = match block {
            Some(b) => quantized(b, dword(at)?, dword(at + 4)?),
            None => [f32::from_bits(dword(at)?), f32::from_bits(dword(at + 4)?), f32::from_bits(dword(at + 8)?)],
        };
        if let Some(m) = transform {
            *p = transformed(m, *p);
        }
    }
    Ok(Triangle { positions, word, matrix })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(parts: &[(u64, Vec<u8>)]) -> impl FnMut(u64) -> Option<u32> + '_ {
        move |at| {
            assert!(at.is_multiple_of(4), "{at:#x}");
            parts.iter().rev().find_map(|(base, bytes)| {
                let o = at.checked_sub(*base)? as usize;
                Some(u32::from_le_bytes(bytes.get(o..o + 4)?.try_into().unwrap()))
            })
        }
    }

    fn dwords(d: &[u32]) -> Vec<u8> {
        d.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn halves(h: &[u16]) -> Vec<u8> {
        h.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn floats(f: &[f32]) -> Vec<u8> {
        f.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The layout: the header, each instance's entry (one table for two
    /// instances of one bottom level, none for one without), each
    /// geometry's entry, field for field.
    #[test]
    fn the_record_is_laid_out_as_documented() {
        let a = [
            Geometry::of(0x1000, 0x2000, R32G32B32_FLOAT, R16_UINT, 16, 9, 12, 0),
            Geometry::of(0x3_0020, 0x4000, QUANTIZED, MESHLETS, 0x8008, 300, 30, 0),
        ];
        let b = [Geometry::of(0x5000, 0, R32G32B32_FLOAT, 0, 12, 3, 0, 0x9000)];
        let m = |x: f32| [x, 0.0, 0.0, 1.0, 0.0, x, 0.0, 2.0, 0.0, 0.0, x, 3.0];
        let instances = [
            Instance { geometries: Some((&a, 7)), word: 0, matrix: m(1.0) },
            Instance { geometries: None, word: 0, matrix: m(2.0) },
            Instance { geometries: Some((&b, 8)), word: 0x8100_0000, matrix: m(3.0) },
            Instance { geometries: Some((&a, 7)), word: 0, matrix: m(4.0) },
        ];
        let r = build(&instances);
        let d = |at: usize| get(&r, at).unwrap();
        assert_eq!(r.len(), HEADER + 4 * INSTANCE + 3 * GEOMETRY);
        assert_eq!([d(0), d(H_INSTANCES), d(H_GEOMETRIES), d(H_BYTES)], [MAGIC, 4, 3, r.len() as u32]);
        let table_a = (HEADER + 4 * INSTANCE) as u32;
        let e = |k: usize, f: usize| d(HEADER + INSTANCE * k + f);
        assert_eq!([e(0, I_TABLE), e(0, I_COUNT), e(0, I_WHY)], [table_a, 2, 0]);
        assert_eq!([e(1, I_TABLE), e(1, I_COUNT), e(1, I_WHY)], [0, 0, WHY_NO_BOTTOM]);
        assert_eq!([e(2, I_TABLE), e(2, I_COUNT), e(2, I_WORD)], [table_a + 2 * GEOMETRY as u32, 1, 0x8100_0000]);
        assert_eq!([e(3, I_TABLE), e(3, I_COUNT)], [table_a, 2]);
        assert_eq!(f32::from_bits(e(3, I_MATRIX)), 4.0);
        assert_eq!(f32::from_bits(e(1, I_MATRIX + 4 * 7)), 2.0);
        let g = |n: u32, f: usize| d(table_a as usize + GEOMETRY * n as usize + f);
        assert_eq!([g(0, G_VERTICES), g(0, G_VERTICES + 4), g(0, G_INDICES)], [0x1000, 0, 0x2000]);
        assert_eq!([g(0, G_FORMATS), g(0, G_STRIDE), g(0, G_COUNT), g(0, G_WHY)], [6 | 57 << 8, 16, 9, 0]);
        assert_eq!([g(1, G_FORMATS), g(1, G_STRIDE), g(1, G_COUNT)], [16 | 53 << 8, 8 | WINDING, 300]);
        assert_eq!(g(2, G_WHY), WHY_TRANSFORM);
    }

    /// Why a geometry is not served: each reason, and the directory's end.
    #[test]
    fn unreadable_geometries_say_why() {
        let ok = |g: Geometry| g.why;
        assert_eq!(ok(Geometry::of(0x1000, 0x2000, 6, 57, 12, 3, 3, 0)), 0);
        assert_eq!(ok(Geometry::of(0x1000, 0x2000, 6, 57, 12, 3, 3, 0x40)), WHY_TRANSFORM);
        assert_eq!(ok(Geometry::of(0x1000, 0x2000, 10, 57, 12, 3, 3, 0)), WHY_FORMAT);
        assert_eq!(ok(Geometry::of(DIRECTORY_END - 12, 0x2000, 6, 57, 12, 1, 3, 0)), 0);
        assert_eq!(ok(Geometry::of(DIRECTORY_END - 8, 0x2000, 6, 57, 12, 1, 3, 0)), WHY_DIRECTORY);
        assert_eq!(ok(Geometry::of(0x1000, DIRECTORY_END, 6, 42, 12, 3, 3, 0)), WHY_DIRECTORY);
        assert_eq!(ok(Geometry::of(0x1002, 0x2000, 6, 57, 12, 3, 3, 0)), WHY_ALIGN);
        assert_eq!(ok(Geometry::of(0x1000, 0x2001, 6, 57, 12, 3, 3, 0)), WHY_ALIGN);
        assert_eq!(ok(Geometry::of(0x1000, 0x2002, 6, 53, 12, 3, 3, 0)), WHY_ALIGN);
        assert_eq!(ok(Geometry::of(0x1000, 0x2002, 6, 57, 12, 3, 3, 0)), 0);
    }

    /// Each vertex format with each index format, through the record: R16
    /// at an address only 2-aligned, R32, meshlets (with the winding bit,
    /// a second group), none; floats and format 16 in each mode.
    #[test]
    fn each_format_is_decoded() {
        let verts: Vec<[f32; 3]> = (0..8).map(|i| [i as f32 + 0.5, -(i as f32) * 2.0, 100.0 + i as f32]).collect();
        let vb6 = 0x10_0000u64;
        let mut f6 = Vec::new();
        for v in &verts {
            f6.extend(floats(v));
            f6.extend([0xcc; 4]);
        }
        // Format 16: C, B, A per vertex; block offsets, mode, scales.
        let vb16 = 0x20_0020u64;
        let packed = |c: u32, b: u32, a: u32| [(c << 8) | (b & 0xff), (a << 16) | (b >> 8)];
        let quant: Vec<[u32; 2]> = (0..8).map(|i| packed(i * 1000 + 7, i * 77 + 1, i * 3)).collect();
        let ib16 = 0x30_0002u64;
        let ib32 = 0x40_0000u64;
        let ib53 = 0x50_0000u64;
        let tris = [[1u32, 4, 6], [7, 4, 6]];
        let r16: Vec<u16> = tris.iter().flatten().map(|&i| i as u16).collect();
        let r32: Vec<u32> = tris.iter().flatten().copied().collect();
        // Meshlets: two groups (bases 0 and 4), two words; triangle 0 the
        // locals 1, 4, 6 of group 0, triangle 1 the locals 3, 0, 2 of group
        // 1; the indices 0-7 at the place of each.
        let words = [1 | 4 << 7 | 6 << 14, 3 | 2 << 14 | 1 << 21];
        let mut m53 = dwords(&[2, 2, 0, 0, 0, 0xdead, 0xbeef, 0, 4, 1, 2, words[0], words[1]]);
        m53.extend(halves(&[0, 1, 2, 3, 4, 5, 6, 7, 0, 0]));
        for mode in [0, 1, 2] {
            let mut b16 = dwords(&[1.5f32.to_bits(), (-2.0f32).to_bits(), 0.25f32.to_bits(), mode]);
            b16.extend(floats(&[0.5, 0.125, 3.0, 0.0]));
            for q in &quant {
                b16.extend(dwords(q));
            }
            let block: [u32; 7] =
                b16[..28].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>().try_into().unwrap();
            let parts = vec![
                (vb6, f6.clone()),
                (vb16 - BLOCK, b16),
                (ib16 & !3, [vec![0xee, 0xee], halves(&r16), vec![0xee, 0xee]].concat()),
                (ib32, dwords(&r32)),
                (ib53, m53.clone()),
            ];
            let geometries = [
                Geometry::of(vb6, ib16, R32G32B32_FLOAT, R16_UINT, 16, 8, 6, 0),
                Geometry::of(vb6, ib32, R32G32B32_FLOAT, R32_UINT, 16, 8, 6, 0),
                Geometry::of(vb16, ib53, QUANTIZED, MESHLETS, 8, 8, 6, 0),
                Geometry::of(vb16, ib53, QUANTIZED, MESHLETS, 0x8008, 8, 6, 0),
                Geometry::of(vb6, 0, R32G32B32_FLOAT, 0, 16, 8, 0, 0),
                Geometry::of(vb16, ib16, QUANTIZED, R16_UINT, 8, 8, 6, 0),
            ];
            let mut m = [0.0; 12];
            m[0] = 9.0;
            let r = build(&[Instance { geometries: Some((&geometries, 1)), word: 5, matrix: m }]);
            let mut read = memory(&parts);
            for (n, g) in geometries.iter().enumerate() {
                for (k, t) in tris.iter().enumerate() {
                    let t = match (g.index_format, g.winding) {
                        (0, _) => [3 * k as u32, 3 * k as u32 + 1, 3 * k as u32 + 2],
                        (_, true) => [t[2], t[1], t[0]],
                        _ => *t,
                    };
                    let want = t.map(|i| {
                        if g.vertex_format == QUANTIZED {
                            quantized(block, quant[i as usize][0], quant[i as usize][1])
                        } else {
                            verts[i as usize]
                        }
                    });
                    let got = triangle(&r, &mut read, 0, n as u32, k as u32).unwrap();
                    assert_eq!(got.positions, want, "mode {mode} geometry {n} triangle {k}");
                    assert_eq!((got.word, got.matrix[0]), (5, 9.0));
                }
            }
            assert_eq!(triangle(&r, &mut read, 1, 0, 0), Err(Miss::Record));
            assert_eq!(triangle(&r, &mut read, 0, 6, 0), Err(Miss::Geometry));
            assert_eq!(triangle(&[], &mut read, 0, 0, 0), Err(Miss::Record));
        }
        // The modes by hand: (c2, c1, c0), (c1, c2, c0), (c0, c1, c2).
        let block = |mode| [0f32.to_bits(), 0f32.to_bits(), 0f32.to_bits(), mode, 1f32.to_bits(), 1f32.to_bits(), 1f32.to_bits()];
        let [d0, d1] = packed(5, 6, 7);
        assert_eq!(quantized(block(0), d0, d1), [7.0, 6.0, 5.0]);
        assert_eq!(quantized(block(1), d0, d1), [6.0, 7.0, 5.0]);
        assert_eq!(quantized(block(9), d0, d1), [5.0, 6.0, 7.0]);
    }

    /// A geometry with a transform the host read is served through its
    /// matrix (in the record after the entry's fields, flagged in its
    /// formats); one whose transform was not read is not.
    #[test]
    fn a_transform_the_host_read_is_served() {
        let vb = 0x10_0000u64;
        let verts = [[1.0f32, 2.0, 3.0], [-4.0, 0.5, 8.0], [0.25, -1.5, 6.0]];
        let parts = vec![(vb, verts.iter().flat_map(|v| floats(v)).collect::<Vec<u8>>())];
        let m = [2.0, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0, -1.0, 0.0, -1.0, 0.0, 0.5];
        let g = [
            Geometry::of_with(vb, 0, R32G32B32_FLOAT, 0, 12, 3, 0, 0x40, Some(m)),
            Geometry::of_with(vb, 0, R32G32B32_FLOAT, 0, 12, 3, 0, 0x40, None),
            Geometry::of_with(vb, 0, R32G32B32_FLOAT, 0, 12, 3, 0, 0, Some(m)),
        ];
        assert_eq!([g[0].why, g[1].why, g[2].why], [0, WHY_TRANSFORM, 0]);
        assert_eq!((g[0].transform.is_some(), g[2].transform), (true, None));
        let r = build(&[Instance { geometries: Some((&g, 1)), ..Default::default() }]);
        let at = HEADER + INSTANCE;
        assert_eq!(get(&r, at + G_FORMATS), Some(R32G32B32_FLOAT | TRANSFORMED));
        assert_eq!(get(&r, at + G_TRANSFORM + 4 * 3), Some(10.0f32.to_bits()));
        assert_eq!(get(&r, at + GEOMETRY + G_FORMATS), Some(R32G32B32_FLOAT));
        let mut read = memory(&parts);
        let t = triangle(&r, &mut read, 0, 0, 0).unwrap();
        assert_eq!(t.positions, [[12.0, 2.0, -1.5], [2.0, 7.0, 0.0], [10.5, 5.0, 2.0]]);
        assert_eq!(t.positions[0], transformed(m, verts[0]));
        assert_eq!(triangle(&r, &mut read, 0, 1, 0), Err(Miss::Unreadable(WHY_TRANSFORM)));
        assert_eq!(triangle(&r, &mut read, 0, 2, 0).unwrap().positions, verts);
    }

    /// A geometry not served, an instance without a table, memory not
    /// there: each says so.
    #[test]
    fn misses_say_why() {
        let g = [Geometry::of(0x1000, 0x2000, 6, 42, 12, 3, 3, 0x30), Geometry::of(0x1000, 0x2000, 6, 42, 12, 3, 3, 0)];
        let r = build(&[Instance { geometries: Some((&g, 1)), ..Default::default() }, Instance::default()]);
        let mut nothing = |_| None;
        assert_eq!(triangle(&r, &mut nothing, 0, 0, 0), Err(Miss::Unreadable(WHY_TRANSFORM)));
        assert_eq!(triangle(&r, &mut nothing, 0, 1, 0), Err(Miss::Memory));
        assert_eq!(triangle(&r, &mut nothing, 1, 0, 0), Err(Miss::Instance(WHY_NO_BOTTOM)));
    }

    /// [`LAYOUT`] names every number this module declares (not the
    /// [`WHYS`] words) and every one of this module's constants the
    /// shader's emitted code names (`emit/hosted_normal.rs`, through
    /// `gr::`), once each, with its value: a constant added to either and
    /// not to the cache key's list fails here.
    #[test]
    fn the_layout_names_every_number_the_shader_compiles_in() {
        let names: Vec<&str> = LAYOUT.iter().map(|(n, _)| *n).collect();
        for (k, n) in names.iter().enumerate() {
            assert!(!names[..k].contains(n), "{n} twice");
        }
        let ident = |s: &str| -> String { s.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect() };
        let own = include_str!("georecord.rs");
        let declared: Vec<String> = own.lines().filter_map(|l| l.strip_prefix("pub const ")).map(ident).collect();
        assert!(declared.len() > 30 && declared.iter().any(|n| n == "LAYOUT"), "{declared:?}");
        for n in declared.iter().filter(|n| !["WHYS", "LAYOUT"].contains(&n.as_str())) {
            assert!(names.contains(&n.as_str()), "{n} is not in LAYOUT");
        }
        let emitted = include_str!("emit/hosted_normal.rs");
        assert!(emitted.contains("use crate::georecord as gr;"));
        let used: Vec<String> = ["gr::", "georecord::"]
            .iter()
            .flat_map(|path| emitted.split(path).skip(1).map(ident))
            .filter(|n| n.starts_with(|c: char| c.is_ascii_uppercase()))
            .collect();
        assert!(used.len() > 20, "{used:?}");
        for n in &used {
            assert!(names.contains(&n.as_str()), "the emitted code names {n}, not in LAYOUT");
        }
        let value = |n: &str| LAYOUT.iter().find(|l| l.0 == n).unwrap().1;
        assert_eq!((value("MAGIC"), value("GEOMETRY"), value("G_TRANSFORM")), (MAGIC.into(), GEOMETRY as u64, G_TRANSFORM as u64));
        assert_eq!((value("BLOCK"), value("TRANSFORMED"), value("DIRECTORY_END")), (BLOCK, TRANSFORMED.into(), DIRECTORY_END));
    }
}
