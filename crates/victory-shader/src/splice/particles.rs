//! The particle collision tracer, `caf96a3229145fa6`
//! (`GpuParticleCollision:CS_CollisionRaytraced`): NOT spliced. Its walk
//! and what a splice would need are here, checked against the title's
//! container by `emit::splice_tests::particles`
//! (`VICTORY_PARTICLES_CONTAINER=<file>`).
//!
//! The walk is the console compiler's inline `RayQuery` template (the
//! 64-bit node test `image_bvh64_intersect_ray`, once, at 0x2630; the
//! short stack in LDS), on t383 (table dword 24 of slot 1, `s[48:49] +
//! 0x60`, 0x227c): origin v46, v48, v51, direction v45, v47, v49, TMax v42
//! (10000 where the particle's reach is negative, 0x23a8), TMin 0; the
//! instance mask a constant's (s41: 0x40 and 0x80 by `cb[s104 + 0x384]`,
//! 0x22e8-0x230c); the cull sign times 0 (no culling, 0x28f0); the nearest
//! triangle (v42 narrowed to the hit's `t`, 0x30b8-0x30c4). A triangle is
//! taken at once where its geometry's opaque bit and its instance's force
//! bits say opaque (0x29d0-0x29dc), else it runs the candidate code
//! (0x29e8-0x3094):
//! - `m` = the instance's contribution (its node's dword 13, low 14 bits,
//!   0x2a1c) plus the geometry's index (the triangle node's dword 12 >> 8,
//!   0x2a78); `t[m]` (`s[20:23]`) dword 0 with any bit of 0x3c000 passes
//!   the triangle through (0x2aa0);
//! - else the triangle's primitive index from its node (dword 13 plus its
//!   slot for slots 0 and 1, else dword 13, 0x2b50), its three indices through the index buffer the
//!   heap holds at `t[m]` dword 3 (six descriptor loops, 0x2b78-0x2dc4),
//!   their texture coordinates through the vertex buffer at `t[m]` dword 4
//!   (two formats: 32-bit pairs or 16-bit snorm pairs times a scale,
//!   0x2e48-0x2f20), weighted by the barycentrics, scaled and offset by
//!   dwords 17-20, the alpha channel of the texture at dword 13 sampled at
//!   a level from its size (`image_sample_l` dmask 0x8, 0x3070), and the
//!   triangle taken if that is at least dword 21 (0x2ae4, 0x3090).
//!
//! The code after the walk (0x3214-0x3450) reads the hit through the
//! nodes: the instance's contribution (dword 13, low 24 bits), the
//! geometry's index, the instance's index (`inst + 0x70`, low 16 bits),
//! the primitive index, and takes `t`, the barycentrics and the node-visit
//! budget's flag (v57); the material record of the hit (0x347c on) after.
//!
//! What a splice would need, and why none is made (none of it is
//! reproduced exactly today):
//! 1. The console's result is not always one lane's own: three first-lane
//!    reads in the candidate code are not in a descriptor loop (0x2bc8 the
//!    index buffer's header offset, 0x2de8 the vertex buffer's heap index,
//!    0x2e3c its stride), so every lane at a candidate in the same step of
//!    the console's walk fetches its texture coordinates through the first
//!    such lane's vertex buffer (the title's source takes these as the same
//!    for every lane). Which lanes share a step follows the console's walk
//!    of its own structure, which no host query follows; a lane's own
//!    values (all a host query can give) are the console's exactly where
//!    the lanes of a step share them, which the title's data (`t[m]`
//!    dwords 3, 4 and those buffers' headers) would have to show.
//! 2. A wave64 program (EXEC in pairs, `s_and_saveexec_b64`): the host
//!    runs it as 32-lane waves (the local-waves form) and the splice's
//!    regions, EXEC copies and checks are the wave32 programs' (one SGPR).
//! 3. The candidate code is not straight-line: ten descriptor loops (six
//!    buffer views, three reads of the texture's descriptor, the sample),
//!    three choices of the vertex format (0x2e48, 0x2e94, 0x2ee4) and two
//!    loads through node addresses under a lane condition. The kept-code
//!    runner of `hosted_sun.rs` runs straight-line code with per-lane
//!    texture views only; this needs per-lane buffer views (raw and typed
//!    16_16 snorm) and selects in place of the branches.
//! 4. The hit record: the instance's index (`inst + 0x70`) and the
//!    triangle node's primitive and geometry fields as DXR's
//!    `InstanceIndex`, `PrimitiveIndex` and `GeometryIndex` are the probe
//!    tracer's inferences (its unknowns U1, U2), not shown to be the same
//!    numbers for this program's structures.

/// The particle collision tracer's hash.
pub const COLLISION: &str = "caf96a3229145fa6";

/// Its node test (the only one), and the candidate code's bounds (the
/// first instruction a non-opaque triangle runs, the alpha comparison).
pub const NODE_TEST: usize = 0x2630;
pub const CANDIDATE: (usize, usize) = (0x29e8, 0x3090);

/// The first-lane reads of the candidate code outside a descriptor loop
/// (item 1 of the module notes).
pub const FIRST_LANE_READS: [usize; 3] = [0x2bc8, 0x2de8, 0x2e3c];

/// The candidate code's descriptor loops: each loop's first-lane read.
pub const DESCRIPTOR_LOOPS: [usize; 10] = [
    0x2b78, 0x2bd8, 0x2c28, 0x2ca8, 0x2d20, 0x2d98, 0x2f68, 0x2fa8, 0x2fe0, 0x3050,
];

/// The alpha sample and the material's dword 21 it is compared with.
pub const ALPHA_SAMPLE: usize = 0x3070;
pub const ALPHA_BOUND: usize = 0x2ae4;
