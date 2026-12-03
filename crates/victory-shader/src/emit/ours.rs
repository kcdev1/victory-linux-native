//! Small shaders of the host's own, emitted as DXIL here (as `rect.rs`
//! emits the rectangle stage) for hosts with no HLSL compiler: on Windows
//! `victory-gpu` compiles their HLSL with `D3DCompile`; Linux has none,
//! and without them what needs them was left out. Each function's comment
//! gives the HLSL it stands for (the source in `victory-gpu`'s `host.rs`).
//!
//! The bindings are where the emitter puts them, not where the HLSL has
//! them, so the host makes these shaders' root signatures itself:
//!
//! - the depth plane pass ([`plane_corners_vs`], [`plane_ps`]): one root
//!   constant, `b0` in [`super::USER_DATA_SPACE`], the view heap slot of
//!   the twin's view, which the pixel shader reads from the heap (the root
//!   signature indexes the view heap directly);
//! - the card compare ([`card_compare_cs`]): [`CARD_SPAN_DWORDS`] root
//!   constants at `b0` in [`super::USER_DATA_SPACE`], and root views in
//!   [`super::ROOT_CBV_SPACE`] whose registers are their root parameter
//!   indices ([`CARD_NOW`], [`CARD_HASHES`], [`CARD_DIFFERS`]), as the
//!   HLSL's root parameters are ordered (the wide compare,
//!   [`card_compare_wide_cs`], the same);
//! - the card gather ([`card_gather_cs`]): [`CARD_GATHER_DWORDS`] root
//!   constants and the root views [`CARD_GATHER_NOW`],
//!   [`CARD_GATHER_DIFFERS`], [`CARD_GATHER_OUT`];
//! - the indirect argument clamp ([`clamp_cs`], `victory-gpu`'s
//!   `indirect.rs`), likewise: [`CLAMP_RECORD_DWORDS`] root constants and
//!   the root views [`CLAMP_SOURCE`], [`CLAMP_COUNT`], [`CLAMP_DEST`],
//!   [`CLAMP_BUDGET`];
//! - the present pass ([`plane_corners_vs`], [`present_ps`], `victory-gpu`'s
//!   `present.rs`): [`PRESENT_DWORDS`] root constants at `b0` in
//!   [`super::USER_DATA_SPACE`], the first the view heap slot of the
//!   presented texture's view, as the depth plane pass has it;
//! - the ambient pass ([`ambient_cs`], `victory-gpu`'s `ambient.rs`):
//!   [`AMBIENT_DWORDS`] root constants at `b0` in
//!   [`super::USER_DATA_SPACE`], the first two the view heap slots of the
//!   light image's view and the sky dome's;
//! - the ray query probe (`ray_query_probe_cs`, tests and diagnostics
//!   builds only; no pass uses it): [`RQ_PROBE_DWORDS`] root constants at
//!   `b0`, the top-level structure as the root SRV [`RQ_PROBE_TLAS`] or a
//!   view from the heap, and the root UAV [`RQ_PROBE_OUT`].
//! - the bounce passes ([`ambient_gi_gather_cs`], [`ambient_gi_apply_cs`],
//!   `ambient.rs` too): [`GI_DWORDS`] root constants at `b0` in
//!   [`super::USER_DATA_SPACE`], the first the view heap slot of the image
//!   read or written, and the root UAV [`GI_REGIONS`] of region colours in
//!   [`super::ROOT_CBV_SPACE`], at the register of its root parameter;
//! - the sampler pass ([`sampler_place_cs`], `victory-gpu`'s
//!   `pipeline/samplers.rs`): no root parameters, one static sampler at
//!   `s0` in [`super::SAMPLER_SPACE`] (as a translated shader's first),
//!   the texture and the image from the heap (slots 0 and 1);
//! - the volume cap ([`volume_cap_cs`], `victory-gpu`'s `air_cap.rs`):
//!   [`VOLUME_CAP_DWORDS`] root constants at `b0` in
//!   [`super::USER_DATA_SPACE`], the first the view heap slot of the
//!   volume's view, and the root UAV [`VOLUME_CAP_COUNTS`] of counters in
//!   [`super::ROOT_CBV_SPACE`], at the register of its root parameter.
//! - the card indices pass ([`rt_indices_cs`], `victory-gpu`'s
//!   `host_rt.rs`): [`RT_INDICES_DWORDS`] root constants at `b0` in
//!   [`super::USER_DATA_SPACE`], the root SRV [`RT_INDICES_FROM`] and the
//!   root UAVs [`RT_INDICES_OUT`] and [`RT_INDICES_COUNTS`] in
//!   [`super::ROOT_CBV_SPACE`], at the registers of their root parameters.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;

/// The card compare's root constants (`cbuffer Span`).
pub const CARD_SPAN_DWORDS: u32 = 6;
/// The card compare's root SRV (`now`): `t1` in [`super::ROOT_CBV_SPACE`],
/// root parameter 1.
pub const CARD_NOW: u8 = 1;
/// The card compare's root UAV of hashes: `u2`, root parameter 2.
pub const CARD_HASHES: u8 = 2;
/// The card compare's root UAV of results (`differs`): `u3`, parameter 3.
pub const CARD_DIFFERS: u8 = 3;

/// The card gather's root constants ([`card_gather_cs`]).
pub const CARD_GATHER_DWORDS: u32 = 8;
/// The card gather's root SRV of the copy: `t1`, root parameter 1.
pub const CARD_GATHER_NOW: u8 = 1;
/// The card gather's root UAV of the compare's results: `u2`, parameter 2.
pub const CARD_GATHER_DIFFERS: u8 = 2;
/// The card gather's root UAV the pieces go to: `u3`, parameter 3.
pub const CARD_GATHER_OUT: u8 = 3;
/// The bytes of a slot of the card gather's output: a 64 KiB piece widened
/// to 16 bytes at both ends fits.
pub const CARD_GATHER_SLOT: u32 = 65536 + 64;
/// Threads of a group of the card gather: one group (one wave) a piece.
pub const CARD_GATHER_THREADS: u32 = 32;

/// The clamp's root constants (`cbuffer Record`).
pub const CLAMP_RECORD_DWORDS: u32 = 6;
/// The clamp's root SRV of the title's records: `t1` in
/// [`super::ROOT_CBV_SPACE`], root parameter 1.
pub const CLAMP_SOURCE: u8 = 1;
/// The clamp's root SRV of the count: `t2`, root parameter 2.
pub const CLAMP_COUNT: u8 = 2;
/// The clamp's root UAV of clamped records: `u3`, root parameter 3.
pub const CLAMP_DEST: u8 = 3;
/// The clamp's root UAV of the list's budget: `u4`, root parameter 4.
pub const CLAMP_BUDGET: u8 = 4;
/// The words of the clamp's budget buffer it writes: the work charged
/// (word 0), the largest group count a mesh record asked for and the
/// groups asked in all (1, 2), then a count of records for each of
/// [`CLAMP_NOTES`] (3 on).
pub const CLAMP_WORDS: usize = 3 + CLAMP_NOTES.len();
/// Why the clamp cut a record or left it empty, by the budget buffer's
/// word that counts them (3 on); the second rule is on with [`CLAMP_POOL`].
/// With [`CLAMP_STRICT`] the first, second and sixth count records of any
/// list, and the fourth also dispatches past 2^22 a dimension, left empty.
pub const CLAMP_NOTES: [&str; 8] = [
    "ahead or strict draws asking past 2^24, left empty",
    "ahead (past a window's first) or strict draws needing an instance cut, left empty",
    "draws cut",
    "dispatches past 65535 a dimension, cut (strict: past 2^22, left empty)",
    "dispatches past 2^20 groups, left empty",
    "ahead mesh dispatches past 65535 or strict past 2^22, left empty",
    "mesh dispatches cut",
    "records a spent budget left empty",
];
/// The bit of the clamp's `flags` constant (with bit 1, ahead) that
/// leaves empty a draw record past the window's first that would need its
/// instances cut, at no cost.
pub const CLAMP_POOL: u32 = 4;
/// The bit of the clamp's `flags` constant (`VICTORY_CLAMP_STRICT=1`) that
/// leaves empty at no cost, in any list and not only ahead of their draws,
/// the records that ask for more than any draw or dispatch the title makes:
/// a draw of more than 2^24 vertices or instances or that would need its
/// instances cut (more than 2^26 vertex instances), a dispatch or mesh
/// dispatch of more than 2^22 groups a dimension. Dispatches of 65,536 to
/// 2^22 groups a dimension are cut to 65,535 as before: the title's tile
/// lists ask for 67,440.
/// Cut, they charged up to 2^26 each, and a few of them spent the list's
/// budget, so the list's later records ran empty (ctw1 and tww2, twice
/// each in 200 s).
pub const CLAMP_STRICT: u32 = 8;
/// The bit of the clamp's `flags` constant (diagnostics builds unless
/// `VICTORY_CLAMP_TALLY=0`, or `VICTORY_CLAMP_TALLY=1`) that tallies what a
/// list's records charge, in the budget buffer's words from
/// [`CLAMP_TALLY_AT`]: for draws, dispatches and mesh dispatches (in that
/// order) the records that charged, the largest single charge, and the
/// work charged; then the largest vertex count and instance count a
/// charging draw ran with. Records a spent budget left empty are not
/// tallied (the notes count them). What
/// filled a list's budget, when the notes say nothing was cut.
pub const CLAMP_TALLY: u32 = 16;
/// The bit of the folded clamp's `flags` constant (`VICTORY_CLAMP_FOLD=1`,
/// [`clamp_fold_cs`]; [`clamp_cs`] and `indirect.rs`'s `SOURCE` have no
/// such bit) that takes each thread's record from a table: the count's
/// root view holds,
/// from the count's offset, [`CLAMP_FOLD_DWORDS`] words a record (its first
/// word in the source records, its first in the clamped ones, its kind,
/// its words and, from bit [`CLAMP_FOLD_LANE_SHIFT`], its place in its
/// run), in place of the record constants' kind and stride and the
/// thread's own number. The records of a list's prelude, of many runs, so
/// clamped by one dispatch. No count bounds them then.
pub const CLAMP_FOLD: u32 = 32;
/// The words of a record of the fold's table ([`CLAMP_FOLD`]).
pub const CLAMP_FOLD_DWORDS: u32 = 4;
/// The bits of a fold table record's fourth word that hold its words;
/// above them its place in its run.
pub const CLAMP_FOLD_LANE_SHIFT: u32 = 8;
/// The first bit of the clamp's `flags` constant that holds the list's
/// budget as a power of two ([`CLAMP_BUDGET_BITS`] bits): 0 is the default
/// 2^27, else 2^n (`VICTORY_CLAMP_BUDGET=n`, 27 to 31).
pub const CLAMP_BUDGET_SHIFT: u32 = 8;
/// The bits of the budget's power ([`CLAMP_BUDGET_SHIFT`]).
pub const CLAMP_BUDGET_BITS: u32 = 5;
/// The budget's power when the flags give none.
pub const CLAMP_BUDGET_POWER: u32 = 27;

/// The budget buffer's first word of the tally ([`CLAMP_TALLY`]).
pub const CLAMP_TALLY_AT: usize = 16;
/// The tally's words: records, largest charge and work, three kinds each;
/// then the largest draw count and instances.
pub const CLAMP_TALLY_WORDS: usize = 11;
/// The budget buffer's words in all: the notes' ([`CLAMP_WORDS`]), unused
/// ones (the wave charge's counts, [`CLAMP_WAVE_AT`]), the tally's, then
/// the counts of records with a zero dimension ([`CLAMP_ZERO_AT`]).
pub const CLAMP_ALL_WORDS: usize = CLAMP_ZERO_AT + CLAMP_ZERO_NOTES.len();
// The budget buffer has 256 bytes (`victory-gpu`'s `HostList::budget`).
const _: () = assert!(CLAMP_ALL_WORDS * 4 <= 256);
/// The bit of the clamp's `flags` constant (`VICTORY_LAUNCH_GUARD`, on
/// unless 0) that writes a dispatch or mesh dispatch record whose group
/// counts, as bounded, hold a 0 beside a count that is not 0 wholly empty,
/// (0, 0, 0). Such a record runs no group either way (D3D12 and Vulkan
/// define a zero count as no work), but no launch with a zero dimension
/// and another not zero reaches the driver: the card's scheduler faulted
/// on a compute launch's thread dimension (Xid 13, SKEDCHECK16
/// CTA_THREAD_DIMENSION_ZERO, Series X, frame 1219 of sx1) and how the
/// driver builds a launch from such a record is not known. The records are
/// counted with the bit or without it ([`CLAMP_ZERO_NOTES`]).
pub const CLAMP_WHOLE: u32 = 64;
/// The budget buffer's first word of the counts of [`CLAMP_ZERO_NOTES`],
/// after the tally's.
pub const CLAMP_ZERO_AT: usize = CLAMP_TALLY_AT + CLAMP_TALLY_WORDS;
/// Dispatch and mesh dispatch records whose bounded group counts hold a 0
/// beside a count that is not 0, by the budget buffer's word that counts
/// them ([`CLAMP_ZERO_AT`] on); a record counted here is not counted in
/// [`CLAMP_NOTES`] (it runs nothing, it was not cut). With
/// [`CLAMP_WHOLE`] each was written (0, 0, 0).
pub const CLAMP_ZERO_NOTES: [&str; 4] = [
    "dispatches of 0 groups in x and more in y or z",
    "dispatches of 0 groups in y or z and more in another",
    "mesh dispatches of 0 groups in x and more in y or z",
    "mesh dispatches of 0 groups in y or z and more in another",
];

/// The lanes of a wave of the folded clamp that charges the budget once a
/// wave ([`clamp_fold_wave_cs`], `VICTORY_CLAMP_WAVE=1`): a record charges
/// at most 2^26, so what the 32 lanes charge together is at most 2^31 and
/// fits 32 bits.
pub const CLAMP_WAVE_LANES: u32 = 32;
/// The budget buffer's first word of what [`clamp_fold_wave_cs`] counts,
/// four words after the notes': the waves that charged (one atomic read
/// and compare-and-swap loop each), the records they charged (cost not 0),
/// the records among them a spent budget left empty, and the parts of a
/// wave whose lanes did not meet again after its first lane's charge
/// (their records were left empty: never seen, it should stay 0).
pub const CLAMP_WAVE_AT: usize = CLAMP_WORDS;
/// The words from [`CLAMP_WAVE_AT`].
pub const CLAMP_WAVE_WORDS: usize = 4;
// In the notes' unused words, before the tally.
const _: () = assert!(CLAMP_WAVE_AT + CLAMP_WAVE_WORDS <= CLAMP_TALLY_AT);
/// The budget buffer's word that counts the mesh dispatch records a clamp
/// of [`clamp_mesh_x_cs`] ran by their first count alone
/// ([`CLAMP_MESH_X_NOTE`]): the one word between the wave counts and the
/// tally, inside [`CLAMP_ALL_WORDS`], so the host zeroes and reads it back
/// as it did; no other clamp writes it.
pub const CLAMP_MESH_X_AT: usize = CLAMP_WAVE_AT + CLAMP_WAVE_WORDS;
/// What [`CLAMP_MESH_X_AT`] counts: the records the rule of
/// [`clamp_mesh_x_cs`] changed. Each would have been counted as the last
/// of [`CLAMP_ZERO_NOTES`] and, with [`CLAMP_WHOLE`], written (0, 0, 0).
pub const CLAMP_MESH_X_NOTE: &str = "mesh dispatches of 0 groups in y or z run as x by 1 by 1";
// Its own word: after the wave counts, before the tally.
const _: () = assert!(CLAMP_MESH_X_AT == 15 && CLAMP_MESH_X_AT < CLAMP_TALLY_AT && CLAMP_MESH_X_AT < CLAMP_ALL_WORDS);
/// The most groups a dispatch record of one row runs whole in a clamp of
/// [`clamp_wide_cs`]: the most groups any dispatch record runs (2^20 in
/// all, the clamps' bound), so the rule lets through no more work than a
/// record of several rows already could ask for.
pub const CLAMP_WIDE_MOST: u32 = 1 << 20;
/// The budget buffer's word that counts the dispatch records a clamp of
/// [`clamp_wide_cs`] ran whole ([`CLAMP_WIDE_NOTE`]): the first word past
/// those every clamp writes ([`CLAMP_ALL_WORDS`]), which the host zeroes
/// and reads back only when it runs those clamps; no other clamp writes
/// it.
pub const CLAMP_WIDE_AT: usize = CLAMP_ALL_WORDS;
/// What [`CLAMP_WIDE_AT`] counts: the records the rule of
/// [`clamp_wide_cs`] changed. Each would have been cut to 65,535 groups
/// and counted as the fourth of [`CLAMP_NOTES`].
pub const CLAMP_WIDE_NOTE: &str = "dispatches of one row past 65535 groups, to 2^20, run whole";
// Its own word, inside the budget buffer's 256 bytes.
const _: () = assert!(CLAMP_WIDE_AT == 31 && (CLAMP_WIDE_AT + 1) * 4 <= 256);

/// The float nearest 1/65535, by which a twin's 16-bit step becomes the
/// depth the title's lighting computes (see the pass in `victory-gpu`).
pub const PLANE_STEP: u32 = 0x3780_0080;

fn element(name: &str, kind: u8, comp: u8, interp: u8, row: Option<u32>, cols: u8, usage: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp,
        row,
        col: 0,
        cols,
        usage,
        half: false,
    }
}

/// `dx.types.ResRet.i32`, which [`Shader`] does not declare itself.
fn res_ret_i32(s: &mut Shader) -> super::bitcode::Ty {
    let i32t = s.t.i32;
    s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5])
}

/// Row `row` (four dwords) of the root constants at `b0`.
fn constants(s: &mut Shader, handle: V, row: u32) -> [V; 4] {
    let (b, r) = (s.entry, s.m.i32(row));
    let ret = s.t.cbuf_ret;
    let loaded = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, ret, 59, &[handle, r]);
    [0, 1, 2, 3].map(|k| s.m.extract(b, loaded, k))
}

/// The pass's vertex shader: one triangle over the whole target.
///
/// ```hlsl
/// float4 corner(uint i : SV_VertexID) : SV_Position {
///     return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
/// }
/// ```
pub fn plane_corners_vs() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.inputs = vec![element("SV_VertexID", 1, 5, 0, Some(0), 1, 1)];
    s.outputs = vec![element("SV_Position", 3, 9, 4, Some(0), 4, 15)];
    let b = s.entry;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let iu = s.m.undef(i32t);
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), iu];
    let i = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
    let one = s.m.i32(1);
    let (four, one_f) = (s.m.f32(4f32.to_bits()), s.m.f32(1f32.to_bits()));
    let mut position = Vec::new();
    for bits in [Bin::And, Bin::LShr] {
        let n = s.m.bin(b, bits, i, one);
        let f = s.m.cast(b, Cast::UiToFp, n, f32t);
        let f = s.m.bin(b, Bin::Mul, f, four);
        position.push(s.m.bin(b, Bin::Sub, f, one_f));
    }
    position.extend([s.m.f32(0), s.m.f32(1f32.to_bits())]);
    for (col, v) in position.into_iter().enumerate() {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), v];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// The pass's pixel shader: the twin's texel under the pixel as its depth.
/// The twin's view is a one-slice, one-mip `Texture2DArray` at the view
/// heap slot the root constant `b0` names; of 16-bit steps (`steps`, an
/// `R16_UINT` view: the step times [`PLANE_STEP`]) or of floats
/// (`R32_FLOAT`).
///
/// ```hlsl
/// Texture2DArray<uint> twin : register(t0);   // <float> for floats
/// float plane(float4 p : SV_Position) : SV_Depth {
///     return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
/// }
/// ```
pub fn plane_ps(steps: bool) -> Vec<u8> {
    let mut s = Shader::new(true);
    s.inputs = vec![element("SV_Position", 3, 9, 4, Some(0), 4, 3)];
    s.outputs = vec![element("SV_Depth", 17, 9, 0, None, 1, 1)];
    s.user_data = 1;
    let user = s.user_data_handle();
    let slot = constants(&mut s, user, 0)[0];
    let b = s.entry;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let iu = s.m.undef(i32t);
    let mut texel = Vec::new();
    for col in 0..2 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), iu];
        let p = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
        texel.push(s.m.cast(b, Cast::FpToSi, p, i32t));
    }
    // Texture2DArray (7), read-only; one component of u32 (5) or f32 (9).
    let props = (7, 0x100 | if steps { 5 } else { 9 });
    let view = s.heap_handle(b, slot, false, false, props);
    let zero = s.m.i32(0);
    let args = [view, zero, texel[0], texel[1], zero, iu, iu, iu];
    let depth = if steps {
        let ret = res_ret_i32(&mut s);
        let r = s.op(b, "textureLoad.i32", Attr::ReadOnly, ret, 66, &args);
        let step = s.m.extract(b, r, 0);
        let step = s.m.cast(b, Cast::UiToFp, step, f32t);
        let scale = s.m.f32(PLANE_STEP);
        s.m.bin(b, Bin::Mul, step, scale)
    } else {
        let ret = s.t.res_ret;
        let r = s.op(b, "textureLoad.f32", Attr::ReadOnly, ret, 66, &args);
        s.m.extract(b, r, 0)
    };
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), depth];
    s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// The present pass's root constants ([`present_ps`]): nine used, padded
/// to whole rows of four (the shader loads the third row whole).
pub const PRESENT_DWORDS: u32 = 12;

/// The bits of -infinity.
const NEGATIVE_INFINITY: u32 = 0xFF80_0000;

/// What [`present_ps`] with `clean` makes of a texel channel of bits
/// `bits`: 1.0 for a NaN or +infinity, 0.0 for -infinity (the bounds a
/// UNORM target would clamp a number that large to, a NaN taken for the
/// brightest as an overflowed highlight is), any number as it is.
/// shortcut: on a float back buffer too, where an infinity was the
/// brightest value and is 1.0 here.
pub fn present_clean(bits: u32) -> u32 {
    if bits & crate::nan_exact::MAGNITUDE < crate::nan_exact::INFINITY {
        bits
    } else if bits == NEGATIVE_INFINITY {
        0
    } else {
        1f32.to_bits()
    }
}

/// The present pass's pixel shader (`victory-gpu`'s `present.rs`, drawn
/// with [`plane_corners_vs`] over a viewport the size of the destination):
/// a presented texture's source rectangle scaled into the destination,
/// read bilinearly with four loads (no sampler to bind), the edges of the
/// rectangle clamped so nothing outside it bleeds in. The view is a
/// one-slice, one-mip `Texture2DArray` of floats at the view heap slot
/// the first root constant names; the others map the pixel's position to
/// the source in texels (`scale`, `offset`: texel centres at whole
/// numbers) and clamp it to the rectangle's first and last texel centres
/// (`lo`, `hi`).
///
/// ```hlsl
/// cbuffer Map : register(b0) { uint slot; float sx, sy, ox, oy, lx, ly, hx, hy; };
/// Texture2DArray<float4> picture : register(t0);
/// float4 present(float4 p : SV_Position) : SV_Target {
///     float2 u = min(max(p.xy * float2(sx, sy) + float2(ox, oy), float2(lx, ly)), float2(hx, hy));
///     int2 a = int2(u);
///     float2 f = u - float2(a);
///     int2 b = min(a + 1, int2(hx, hy));
///     float4 top = lerp(picture.Load(int4(a.x, a.y, 0, 0)), picture.Load(int4(b.x, a.y, 0, 0)), f.x);
///     float4 bottom = lerp(picture.Load(int4(a.x, b.y, 0, 0)), picture.Load(int4(b.x, b.y, 0, 0)), f.x);
///     return lerp(top, bottom, f.y);
/// }
/// ```
///
/// With `clean` (`VICTORY_NAN_EXACT`, [`crate::nan_exact`]) each texel
/// read goes through [`present_clean`] first: a NaN or +infinity is 1, a
/// -infinity 0, told by the float's bits, which a compiler cannot fold away
/// as it may `x != x`. Without it a NaN texel of a float picture makes NaN
/// of the up to four window pixels that blend it, and a UNORM back buffer
/// stores a NaN as 0: black specks. A texel of a UNORM picture is never
/// changed. (From mandy a8d2f48e3, `leonida-gpu/src/compose.rs`, after
/// aki-runtime 33c21b9: its composer clamps the same way.)
///
/// ```hlsl
/// float clean(float x) {
///     uint b = asuint(x);
///     return (b & 0x7FFFFFFFu) >= 0x7F800000u ? (b == 0xFF800000u ? 0.0 : 1.0) : x;
/// }
/// ```
pub fn present_ps(clean: bool) -> Vec<u8> {
    let mut s = Shader::new(true);
    s.inputs = vec![element("SV_Position", 3, 9, 4, Some(0), 4, 3)];
    s.outputs = vec![element("SV_Target", 16, 9, 0, Some(0), 4, 15)];
    s.user_data = PRESENT_DWORDS;
    let user = s.user_data_handle();
    let [slot, sx, sy, ox] = constants(&mut s, user, 0);
    let [oy, lx, ly, hx] = constants(&mut s, user, 1);
    let [hy, _, _, _] = constants(&mut s, user, 2);
    let b = s.entry;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let float = |s: &mut Shader, v: V| s.m.cast(b, Cast::Bitcast, v, f32t);
    let iu = s.m.undef(i32t);
    // Per axis: the texel position, its whole part (`a`), the next texel
    // inside the rectangle (`b`) and the fraction between them.
    let mut axes = Vec::new();
    for (col, scale, offset, lo, hi) in [(0u8, sx, ox, lx, hx), (1, sy, oy, ly, hy)] {
        let [scale, offset, lo, hi] = [scale, offset, lo, hi].map(|v| float(&mut s, v));
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), iu];
        let p = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
        let u = s.m.bin(b, Bin::Mul, p, scale);
        let u = s.m.bin(b, Bin::Add, u, offset);
        // FMax (35), FMin (36).
        let u = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[u, lo]);
        let u = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[u, hi]);
        let a = s.m.cast(b, Cast::FpToSi, u, i32t);
        let whole = s.m.cast(b, Cast::SiToFp, a, f32t);
        let fraction = s.m.bin(b, Bin::Sub, u, whole);
        let last = s.m.cast(b, Cast::FpToSi, hi, i32t);
        let one = s.m.i32(1);
        let next = s.m.bin(b, Bin::Add, a, one);
        // UMin (40): both are whole texel numbers, not negative.
        let next = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[next, last]);
        axes.push((a, next, fraction));
    }
    let [(ax, bx, fx), (ay, by, fy)] = [axes[0], axes[1]];
    // Texture2DArray (7), read-only; four components of f32 (0x409).
    let view = s.heap_handle(b, slot, false, false, (7, 0x409));
    let zero = s.m.i32(0);
    let ret = s.t.res_ret;
    let load = |s: &mut Shader, x: V, y: V| {
        let args = [view, zero, x, y, zero, iu, iu, iu];
        let r = s.op(b, "textureLoad.f32", Attr::ReadOnly, ret, 66, &args);
        [0, 1, 2, 3].map(|k| {
            let x = s.m.extract(b, r, k);
            if !clean {
                return x;
            }
            // [`present_clean`], on the bits.
            let bits = s.m.cast(b, Cast::Bitcast, x, i32t);
            let magnitude = s.m.i32(crate::nan_exact::MAGNITUDE);
            let abs = s.m.bin(b, Bin::And, bits, magnitude);
            let (infinity, below) = (s.m.i32(crate::nan_exact::INFINITY), s.m.i32(NEGATIVE_INFINITY));
            let bad = s.m.cmp(b, pred::IUGE, abs, infinity);
            let least = s.m.cmp(b, pred::EQ, bits, below);
            let (none, full) = (s.m.f32(0), s.m.f32(1f32.to_bits()));
            let bound = s.m.select(b, least, none, full);
            s.m.select(b, bad, bound, x)
        })
    };
    let corners = [load(&mut s, ax, ay), load(&mut s, bx, ay), load(&mut s, ax, by), load(&mut s, bx, by)];
    // lerp(x, y, t) = x + (y - x) * t
    let lerp = |s: &mut Shader, x: V, y: V, t: V| {
        let d = s.m.bin(b, Bin::Sub, y, x);
        let d = s.m.bin(b, Bin::Mul, d, t);
        s.m.bin(b, Bin::Add, x, d)
    };
    for col in 0..4 {
        let top = lerp(&mut s, corners[0][col], corners[1][col], fx);
        let bottom = lerp(&mut s, corners[2][col], corners[3][col], fx);
        let v = lerp(&mut s, top, bottom, fy);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), v];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// The compare of a copy in the card's memory with its bytes from before:
/// one thread per 64 KiB piece hashes the piece 16 bytes at a time and
/// stores the hash, or compares it with the stored one (`differs` gets 1
/// where they differ) and with `compare == 2` stores it too.
///
/// ```hlsl
/// cbuffer Span : register(b0) { uint first, skew, size, pieces, out_at, compare; };
/// ByteAddressBuffer now;  RWByteAddressBuffer hashes, differs;
/// [numthreads(64, 1, 1)]
/// void main(uint3 id : SV_DispatchThreadID) {
///     if (id.x >= pieces) return;
///     uint piece = first + id.x;
///     uint lo = piece * 65536u;
///     lo = lo > skew ? lo - skew : 0u;
///     uint hi = min((piece + 1u) * 65536u - skew, size);
///     lo = lo & ~15u;
///     hi = (hi + 15u) & ~15u;
///     uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
///     for (uint at = lo; at < hi; at += 16u) {
///         h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
///         h = h.yzwx ^ (h >> 15);
///     }
///     if (compare != 0u) {
///         differs.Store(out_at + id.x * 4u, any(h != hashes.Load4(piece * 16u)) ? 1u : 0u);
///         if (compare == 2u) hashes.Store4(piece * 16u, h);
///     } else {
///         hashes.Store4(piece * 16u, h);
///     }
/// }
/// ```
pub fn card_compare_cs() -> Vec<u8> {
    const SEED: [u32; 4] = CARD_SEED;
    const MIX: [u32; 4] = CARD_MIX;
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.user_data = CARD_SPAN_DWORDS;
    let user = s.user_data_handle();
    let [first, skew, size, pieces] = constants(&mut s, user, 0);
    let [out_at, compare, _, _] = constants(&mut s, user, 1);
    let now = s.root_srv_handle(CARD_NOW);
    let hashes = s.root_uav_handle(CARD_HASHES);
    let differs = s.root_uav_handle(CARD_DIFFERS);
    let (i32t, void) = (s.t.i32, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let x = s.m.i32(0);
    let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[x]);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (iu, all, one_lane, align) = (s.m.undef(i32t), s.m.i8(15), s.m.i8(1), k(&mut s, 4));

    let (pre, head, body, after, check, store, exit) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );
    let past = s.m.cmp(b, pred::IUGE, id, pieces);
    s.m.terminate(b, Term::CondBr(past, exit, pre));

    // The piece's bytes in the copy, widened to 16.
    let c = pre;
    let piece = s.m.bin(c, Bin::Add, first, id);
    let sixteen_bits = k(&mut s, 16);
    let lo = s.m.bin(c, Bin::Shl, piece, sixteen_bits);
    let (zero, one) = (k(&mut s, 0), k(&mut s, 1));
    let above = s.m.cmp(c, pred::IUGT, lo, skew);
    let less = s.m.bin(c, Bin::Sub, lo, skew);
    let lo = s.m.select(c, above, less, zero);
    let next = s.m.bin(c, Bin::Add, piece, one);
    let end = s.m.bin(c, Bin::Shl, next, sixteen_bits);
    let end = s.m.bin(c, Bin::Sub, end, skew);
    // UMin (as `dx.op.binary`).
    let hi = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[end, size]);
    let (fifteen, not_fifteen) = (k(&mut s, 15), k(&mut s, !15));
    let lo = s.m.bin(c, Bin::And, lo, not_fifteen);
    let hi = s.m.bin(c, Bin::Add, hi, fifteen);
    let hi = s.m.bin(c, Bin::And, hi, not_fifteen);
    s.m.terminate(c, Term::Br(head));

    // The loop: `at` and the hash at its head.
    let at = s.m.phi(head, i32t);
    let h: [V; 4] = std::array::from_fn(|_| s.m.phi(head, i32t));
    let more = s.m.cmp(head, pred::IULT, at, hi);
    s.m.terminate(head, Term::CondBr(more, body, after));
    let loaded = s.op(body, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[now, at, iu, all, align]);
    let mixed: [V; 4] = std::array::from_fn(|n| {
        let word = s.m.extract(body, loaded, n as u32);
        let x = s.m.bin(body, Bin::Xor, h[n], word);
        let m = s.m.i32(MIX[n]);
        s.m.bin(body, Bin::Mul, x, m)
    });
    let shift = k(&mut s, 15);
    let turned: [V; 4] = std::array::from_fn(|n| {
        let down = s.m.bin(body, Bin::LShr, mixed[n], shift);
        s.m.bin(body, Bin::Xor, mixed[(n + 1) % 4], down)
    });
    let step = k(&mut s, 16);
    let at_next = s.m.bin(body, Bin::Add, at, step);
    s.m.terminate(body, Term::Br(head));
    s.m.set_phi(at, vec![(lo, pre), (at_next, body)]);
    for n in 0..4 {
        let seed = s.m.i32(SEED[n]);
        s.m.set_phi(h[n], vec![(seed, pre), (turned[n], body)]);
    }

    let four = k(&mut s, 4);
    let hash_at = s.m.bin(after, Bin::Shl, piece, four);
    let compared = s.m.cmp(after, pred::NE, compare, zero);
    s.m.terminate(after, Term::CondBr(compared, check, store));

    // Compared with the stored hash; stored too when told 2.
    let stored = s.op(check, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[hashes, hash_at, iu, all, align]);
    let mut differ = None;
    for (n, &h) in h.iter().enumerate() {
        let old = s.m.extract(check, stored, n as u32);
        let ne = s.m.cmp(check, pred::NE, h, old);
        differ = Some(match differ {
            Some(d) => s.m.bin(check, Bin::Or, d, ne),
            None => ne,
        });
    }
    let flag = s.m.cast(check, Cast::ZExt, differ.expect("four words"), i32t);
    let two = k(&mut s, 2);
    let word = s.m.bin(check, Bin::Shl, id, two);
    let word = s.m.bin(check, Bin::Add, out_at, word);
    let args = [differs, word, iu, flag, iu, iu, iu, one_lane, align];
    s.op(check, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    let keep = s.m.cmp(check, pred::EQ, compare, two);
    s.m.terminate(check, Term::CondBr(keep, store, exit));

    let args = [hashes, hash_at, iu, h[0], h[1], h[2], h[3], all, align];
    s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(store, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The card compare's starting hash.
pub const CARD_SEED: [u32; 4] = [0x9E37_79B9, 0x85EB_CA6B, 0xC2B2_AE35, 0x27D4_EB2F];
/// The card compare's odd multipliers, one a word of the hash.
pub const CARD_MIX: [u32; 4] = [0x0100_0193, 0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D];
/// What the wide compare ([`card_compare_wide_cs`]) mixes into a thread's
/// starting hash, times the thread's number plus one: the same bytes at
/// another place in the piece hash otherwise.
pub const CARD_LANE: [u32; 4] = [0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D, 0x27D4_EB2F];
/// Threads of a group of the wide compare: one group a piece.
pub const CARD_HASH_THREADS: u32 = 64;
/// The bytes of a piece each thread of the wide compare hashes; the last
/// thread hashes what is left past its own (16 more bytes at most: the
/// widening to 16).
pub const CARD_HASH_PART: u32 = 1024;

/// The wide card compare (`VICTORY_CARD_HASH64=1` in `victory-gpu`): what
/// [`card_compare_cs`] does, one group of [`CARD_HASH_THREADS`] per 64 KiB
/// piece instead of one thread. Each thread hashes [`CARD_HASH_PART`]
/// bytes of the piece with the same steps, from a start of its own
/// ([`CARD_LANE`]); the hashes go to group shared memory, and after the
/// group's barrier the first thread adds them up (each word wrapping) and
/// compares or stores the sum as the one-thread compare does its hash. A
/// pass of few pieces took the time of a whole piece walked by one thread,
/// 4,096 loads one after the other, with the card all but idle; here a
/// thread walks 64.
///
/// It is another hash: the hashes it stores are only compared by itself.
/// The host picks one program for the run and uses it for the hashes
/// after a send and for the compare after the lists, so the two always
/// agree. A change of one 16-byte word changes its thread's hash (each
/// step maps the state one to one) and so the sum. [`card_hash_wide`] is
/// the CPU model.
///
/// Idea and HLSL from the scarlett fork (f748fb55, `host.rs`, there from
/// vipc d8ef24b0), re-typed as our own DXIL. A thread's bytes are cut with
/// lengths instead of ends (`lo + min(lane * 1024, hi - lo)`), which is the
/// same where nothing wraps and stays in the piece where it would, after
/// `hi` is raised to `lo` for a piece past the copy's end (scarlett's
/// `min(.., hi)` reads nothing there either).
///
/// ```hlsl
/// cbuffer Span : register(b0) { uint first, skew, size, pieces, out_at, compare; };
/// ByteAddressBuffer now;  RWByteAddressBuffer hashes, differs;
/// groupshared uint4 part[64];
/// [numthreads(64, 1, 1)]
/// void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
///     uint piece = first + group.x;
///     uint lo = piece * 65536u;
///     lo = lo > skew ? lo - skew : 0u;
///     uint hi = min((piece + 1u) * 65536u - skew, size);
///     lo = lo & ~15u;
///     hi = (hi + 15u) & ~15u;
///     hi = hi < lo ? lo : hi;  // a piece past the end: nothing
///     uint from = lo + min(lane * 1024u, hi - lo);
///     uint to = lane == 63u ? hi : from + min(1024u, hi - from);
///     uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu)
///         ^ ((lane + 1u) * uint4(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu));
///     for (uint at = from; at < to; at += 16u) {
///         h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
///         h = h.yzwx ^ (h >> 15);
///     }
///     part[lane] = h;
///     GroupMemoryBarrierWithGroupSync();
///     if (lane != 0u) return;
///     uint4 sum = part[0];
///     for (uint i = 1u; i < 64u; i++) sum += part[i];
///     if (compare != 0u) {
///         differs.Store(out_at + group.x * 4u, any(sum != hashes.Load4(piece * 16u)) ? 1u : 0u);
///         if (compare == 2u) hashes.Store4(piece * 16u, sum);
///     } else {
///         hashes.Store4(piece * 16u, sum);
///     }
/// }
/// ```
///
/// The host dispatches one group per piece (at most 65,535 a dispatch).
pub fn card_compare_wide_cs() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([CARD_HASH_THREADS, 1, 1]);
    s.user_data = CARD_SPAN_DWORDS;
    s.lds_dwords = 4 * CARD_HASH_THREADS;
    let user = s.user_data_handle();
    let [first, skew, size, _pieces] = constants(&mut s, user, 0);
    let [out_at, compare, _, _] = constants(&mut s, user, 1);
    let now = s.root_srv_handle(CARD_NOW);
    let hashes = s.root_uav_handle(CARD_HASHES);
    let differs = s.root_uav_handle(CARD_DIFFERS);
    let (i32t, void) = (s.t.i32, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let x = k(&mut s, 0);
    let group = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[x]);
    let lane = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[x]);
    let (iu, all, one_lane, align) = (s.m.undef(i32t), s.m.i8(15), s.m.i8(1), k(&mut s, 4));
    let umin = |s: &mut Shader, block: usize, a: V, c: V| s.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[a, c]);

    let (head, body, after, sum, check, store, exit) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );

    // The piece's bytes in the copy, widened to 16, as the one-thread
    // compare cuts them.
    let piece = s.m.bin(b, Bin::Add, first, group);
    let sixteen_bits = k(&mut s, 16);
    let lo = s.m.bin(b, Bin::Shl, piece, sixteen_bits);
    let (zero, one) = (k(&mut s, 0), k(&mut s, 1));
    let above = s.m.cmp(b, pred::IUGT, lo, skew);
    let less = s.m.bin(b, Bin::Sub, lo, skew);
    let lo = s.m.select(b, above, less, zero);
    let next = s.m.bin(b, Bin::Add, piece, one);
    let end = s.m.bin(b, Bin::Shl, next, sixteen_bits);
    let end = s.m.bin(b, Bin::Sub, end, skew);
    let hi = umin(&mut s, b, end, size);
    let (fifteen, not_fifteen) = (k(&mut s, 15), k(&mut s, !15));
    let lo = s.m.bin(b, Bin::And, lo, not_fifteen);
    let hi = s.m.bin(b, Bin::Add, hi, fifteen);
    let hi = s.m.bin(b, Bin::And, hi, not_fifteen);
    // A piece past the copy's end (none is dispatched today) is empty, as
    // the one-thread compare's loop is: else `hi - lo` would wrap and the
    // first 63 threads read a kilobyte each past it.
    let short = s.m.cmp(b, pred::IULT, hi, lo);
    let hi = s.m.select(b, short, lo, hi);
    // This thread's part of them; the last takes the rest.
    let part_bits = k(&mut s, CARD_HASH_PART.trailing_zeros());
    let offset = s.m.bin(b, Bin::Shl, lane, part_bits);
    let room = s.m.bin(b, Bin::Sub, hi, lo);
    let offset = umin(&mut s, b, offset, room);
    let from = s.m.bin(b, Bin::Add, lo, offset);
    let left = s.m.bin(b, Bin::Sub, hi, from);
    let part = k(&mut s, CARD_HASH_PART);
    let len = umin(&mut s, b, part, left);
    let to = s.m.bin(b, Bin::Add, from, len);
    let last = k(&mut s, CARD_HASH_THREADS - 1);
    let is_last = s.m.cmp(b, pred::EQ, lane, last);
    let to = s.m.select(b, is_last, hi, to);
    let number = s.m.bin(b, Bin::Add, lane, one);
    let seeds: [V; 4] = std::array::from_fn(|n| {
        let m = s.m.i32(CARD_LANE[n]);
        let own = s.m.bin(b, Bin::Mul, number, m);
        let seed = s.m.i32(CARD_SEED[n]);
        s.m.bin(b, Bin::Xor, seed, own)
    });
    s.m.terminate(b, Term::Br(head));

    // The loop, as the one-thread compare's.
    let at = s.m.phi(head, i32t);
    let h: [V; 4] = std::array::from_fn(|_| s.m.phi(head, i32t));
    let more = s.m.cmp(head, pred::IULT, at, to);
    s.m.terminate(head, Term::CondBr(more, body, after));
    let loaded = s.op(body, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[now, at, iu, all, align]);
    let mixed: [V; 4] = std::array::from_fn(|n| {
        let word = s.m.extract(body, loaded, n as u32);
        let x = s.m.bin(body, Bin::Xor, h[n], word);
        let m = s.m.i32(CARD_MIX[n]);
        s.m.bin(body, Bin::Mul, x, m)
    });
    let shift = k(&mut s, 15);
    let turned: [V; 4] = std::array::from_fn(|n| {
        let down = s.m.bin(body, Bin::LShr, mixed[n], shift);
        s.m.bin(body, Bin::Xor, mixed[(n + 1) % 4], down)
    });
    let step = k(&mut s, 16);
    let at_next = s.m.bin(body, Bin::Add, at, step);
    s.m.terminate(body, Term::Br(head));
    s.m.set_phi(at, vec![(from, b), (at_next, body)]);
    for n in 0..4 {
        s.m.set_phi(h[n], vec![(seeds[n], b), (turned[n], body)]);
    }

    // Every thread's hash to group shared memory; every thread gets here,
    // so all meet at the barrier (sync and group shared memory: 1 | 8).
    let lds = s.lds();
    let two = k(&mut s, 2);
    let base = s.m.bin(after, Bin::Shl, lane, two);
    for (n, &word) in h.iter().enumerate() {
        let index = s.m.i32(n as u32);
        let index = s.m.bin(after, Bin::Add, base, index);
        let ptr = s.m.element(after, lds, index);
        s.m.store(after, ptr, word);
    }
    let mode = k(&mut s, 1 | 8);
    s.op(after, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    let first_lane = s.m.cmp(after, pred::EQ, lane, zero);
    s.m.terminate(after, Term::CondBr(first_lane, sum, exit));

    // The first thread adds them up.
    let mut total: [Option<V>; 4] = [None; 4];
    for i in 0..CARD_HASH_THREADS {
        for (n, t) in total.iter_mut().enumerate() {
            let index = s.m.i32(4 * i + n as u32);
            let ptr = s.m.element(sum, lds, index);
            let word = s.m.load(sum, ptr);
            *t = Some(match *t {
                Some(t) => s.m.bin(sum, Bin::Add, t, word),
                None => word,
            });
        }
    }
    let total = total.map(|t| t.expect("64 threads"));
    let four = k(&mut s, 4);
    let hash_at = s.m.bin(sum, Bin::Shl, piece, four);
    let compared = s.m.cmp(sum, pred::NE, compare, zero);
    s.m.terminate(sum, Term::CondBr(compared, check, store));

    // Compared with the stored hash; stored too when told 2.
    let stored = s.op(check, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[hashes, hash_at, iu, all, align]);
    let mut differ = None;
    for (n, &t) in total.iter().enumerate() {
        let old = s.m.extract(check, stored, n as u32);
        let ne = s.m.cmp(check, pred::NE, t, old);
        differ = Some(match differ {
            Some(d) => s.m.bin(check, Bin::Or, d, ne),
            None => ne,
        });
    }
    let flag = s.m.cast(check, Cast::ZExt, differ.expect("four words"), i32t);
    let word = s.m.bin(check, Bin::Shl, group, two);
    let word = s.m.bin(check, Bin::Add, out_at, word);
    let args = [differs, word, iu, flag, iu, iu, iu, one_lane, align];
    s.op(check, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    let keep = s.m.cmp(check, pred::EQ, compare, two);
    s.m.terminate(check, Term::CondBr(keep, store, exit));

    let args = [hashes, hash_at, iu, total[0], total[1], total[2], total[3], all, align];
    s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(store, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The bytes `[lo, hi)` of piece `piece` of a copy whose buffer is `size`
/// bytes, `skew` bytes of title memory into its piece 0, widened to 16 as
/// both compares widen them (wrapping as their 32-bit sums do).
pub fn card_piece_bytes(piece: u32, skew: u32, size: u32) -> (u32, u32) {
    let lo = piece.wrapping_mul(65536);
    let lo = if lo > skew { lo - skew } else { 0 };
    let hi = piece.wrapping_add(1).wrapping_mul(65536).wrapping_sub(skew).min(size);
    (lo & !15, hi.wrapping_add(15) & !15)
}

/// One step of the compares' hash: the 16 bytes `word` into `h`.
fn card_hash_step(h: [u32; 4], word: [u32; 4]) -> [u32; 4] {
    let mixed: [u32; 4] = std::array::from_fn(|n| (h[n] ^ word[n]).wrapping_mul(CARD_MIX[n]));
    std::array::from_fn(|n| mixed[(n + 1) % 4] ^ (mixed[n] >> 15))
}

/// `h` stepped over the bytes `[from, to)` of `now` (a multiple of 16
/// apart), 16 at a time; bytes past the end of `now` count as zeros.
fn card_hash_walk(mut h: [u32; 4], now: &[u8], from: u32, to: u32) -> [u32; 4] {
    let mut at = from as usize;
    while at < to as usize {
        let word = std::array::from_fn(|n| {
            let mut b = [0u8; 4];
            for (k, b) in b.iter_mut().enumerate() {
                *b = now.get(at + 4 * n + k).copied().unwrap_or(0);
            }
            u32::from_le_bytes(b)
        });
        h = card_hash_step(h, word);
        at += 16;
    }
    h
}

/// The CPU model of [`card_compare_cs`]: the hash it makes of the bytes
/// `[lo, hi)` of `now` ([`card_piece_bytes`]).
pub fn card_hash_one(now: &[u8], lo: u32, hi: u32) -> [u32; 4] {
    card_hash_walk(CARD_SEED, now, lo, hi)
}

/// The bytes `[from, to)` thread `lane` of [`card_compare_wide_cs`] hashes
/// of a piece's `[lo, hi)` ([`card_piece_bytes`]): a kilobyte, the last
/// thread what is left; none of a piece past the copy's end (`hi < lo`).
pub fn card_wide_part(lane: u32, lo: u32, hi: u32) -> (u32, u32) {
    let hi = if hi < lo { lo } else { hi };
    let from = lo + (lane * CARD_HASH_PART).min(hi - lo);
    let to = if lane == CARD_HASH_THREADS - 1 { hi } else { from + CARD_HASH_PART.min(hi - from) };
    (from, to)
}

/// The CPU model of [`card_compare_wide_cs`]: the sum it makes of the
/// bytes `[lo, hi)` of `now`.
pub fn card_hash_wide(now: &[u8], lo: u32, hi: u32) -> [u32; 4] {
    let mut sum = [0u32; 4];
    for lane in 0..CARD_HASH_THREADS {
        let (from, to) = card_wide_part(lane, lo, hi);
        let seed = std::array::from_fn(|n| CARD_SEED[n] ^ (lane + 1).wrapping_mul(CARD_LANE[n]));
        let h = card_hash_walk(seed, now, from, to);
        for n in 0..4 {
            sum[n] = sum[n].wrapping_add(h[n]);
        }
    }
    sum
}

/// The gather of the pieces the card compare flagged ([`card_compare_cs`]),
/// in the same submission, right after it: one group (one wave of 32) per
/// piece of a range of a copy in the card's memory. A flagged piece is
/// copied, widened to 16 bytes as the compare reads it, into slot `rank`
/// of `out` (PC memory), `rank` being how many of the plan's results
/// before it (from byte `base` of `differs` on) are flagged, if there is
/// that slot: the CPU, which ranks the same results the same way, then
/// reads it there, with no fetch and no wait of its own.
///
/// ```hlsl
/// cbuffer Span : register(b0) { uint first, skew, size, pieces, out_at, base, slots, pad; };
/// ByteAddressBuffer now;  RWByteAddressBuffer differs, out;
/// [WaveSize(32)] [numthreads(32, 1, 1)]
/// void main(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
///     uint own = out_at + g.x * 4u;
///     if (differs.Load(own) == 0u) return;
///     uint n = 0u;
///     for (uint w = base; w < own; w += 128u) {
///         uint word = w + t.x * 4u;
///         bool prior = word < own;
///         uint flag = differs.Load(prior ? word : own);
///         n += prior && flag != 0u ? 1u : 0u;
///     }
///     uint slot = WaveActiveSum(n);
///     if (slot >= slots) return;
///     uint piece = first + g.x;
///     uint lo = piece * 65536u;
///     lo = lo > skew ? lo - skew : 0u;
///     uint hi = min((piece + 1u) * 65536u - skew, size);
///     lo = lo & ~15u;
///     hi = (hi + 15u) & ~15u;
///     for (uint at = lo + t.x * 16u; at < hi; at += 512u)
///         out.Store4(slot * 65600u + (at - lo), now.Load4(at));
/// }
/// ```
///
/// `out` may also be a buffer in the card's memory that the host then
/// copies to PC memory (its `VICTORY_CARD_GATHER_LOCAL`), and `slots` may
/// then be below the host's 1,024: only the slots it copies. The copy
/// loop's `Load4` and `Store4` declare alignment 4; dxil-spirv (the build
/// of 2026-12) makes each one `uvec4` access through a buffer address
/// declared `Aligned 4` whatever the DXIL alignment says (16 gives the same
/// SPIR-V), so declaring 16 here changes nothing on vkd3d-proton.
pub fn card_gather_cs() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([CARD_GATHER_THREADS, 1, 1]);
    s.wave_size = Some(CARD_GATHER_THREADS);
    s.user_data = CARD_GATHER_DWORDS;
    let user = s.user_data_handle();
    let [first, skew, size, _pieces] = constants(&mut s, user, 0);
    let [out_at, base, slots, _] = constants(&mut s, user, 1);
    let now = s.root_srv_handle(CARD_GATHER_NOW);
    let differs = s.root_uav_handle(CARD_GATHER_DIFFERS);
    let out = s.root_uav_handle(CARD_GATHER_OUT);
    let (i32t, void) = (s.t.i32, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let x = k(&mut s, 0);
    let group = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[x]);
    let thread = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[x]);
    let (iu, all, one_lane, align) = (s.m.undef(i32t), s.m.i8(15), s.m.i8(1), k(&mut s, 4));

    let (scan, scan_head, scan_body, ranked, pre, head, body, exit) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );
    // Flagged by the compare?
    let two = k(&mut s, 2);
    let own = s.m.bin(b, Bin::Shl, group, two);
    let own = s.m.bin(b, Bin::Add, out_at, own);
    let flag = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[differs, own, iu, one_lane, align]);
    let flag = s.m.extract(b, flag, 0);
    let zero = k(&mut s, 0);
    let clean = s.m.cmp(b, pred::EQ, flag, zero);
    s.m.terminate(b, Term::CondBr(clean, exit, scan));

    // Scan with the same loop bound in every lane so all 32 participate
    // in the sum. In the last step lanes beyond the prefix read `own`, a
    // known in-bounds word, and contribute zero.
    let four = k(&mut s, 4);
    let lane_offset = s.m.bin(scan, Bin::Shl, thread, two);
    s.m.terminate(scan, Term::Br(scan_head));
    let w = s.m.phi(scan_head, i32t);
    let n = s.m.phi(scan_head, i32t);
    let more = s.m.cmp(scan_head, pred::IULT, w, own);
    s.m.terminate(scan_head, Term::CondBr(more, scan_body, ranked));
    let word = s.m.bin(scan_body, Bin::Add, w, lane_offset);
    let prior = s.m.cmp(scan_body, pred::IULT, word, own);
    let word = s.m.select(scan_body, prior, word, own);
    let d = s.op(scan_body, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[differs, word, iu, one_lane, align]);
    let d = s.m.extract(scan_body, d, 0);
    let set = s.m.cmp(scan_body, pred::NE, d, zero);
    let set = s.m.bin(scan_body, Bin::And, prior, set);
    let set = s.m.cast(scan_body, Cast::ZExt, set, i32t);
    let n_next = s.m.bin(scan_body, Bin::Add, n, set);
    let stride = k(&mut s, 4 * CARD_GATHER_THREADS);
    let w_next = s.m.bin(scan_body, Bin::Add, w, stride);
    s.m.terminate(scan_body, Term::Br(scan_head));
    s.m.set_phi(w, vec![(base, scan), (w_next, scan_body)]);
    s.m.set_phi(n, vec![(zero, scan), (n_next, scan_body)]);
    let c = ranked;
    let (sum, unsigned) = (s.m.i8(0), s.m.i8(1));
    let slot = s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[n, sum, unsigned]);
    let full = s.m.cmp(c, pred::IUGE, slot, slots);
    s.m.terminate(c, Term::CondBr(full, exit, pre));

    // The piece's bytes in the copy, widened to 16, as the compare takes them.
    let c = pre;
    let piece = s.m.bin(c, Bin::Add, first, group);
    let sixteen_bits = k(&mut s, 16);
    let lo = s.m.bin(c, Bin::Shl, piece, sixteen_bits);
    let one = k(&mut s, 1);
    let above = s.m.cmp(c, pred::IUGT, lo, skew);
    let less = s.m.bin(c, Bin::Sub, lo, skew);
    let lo = s.m.select(c, above, less, zero);
    let next = s.m.bin(c, Bin::Add, piece, one);
    let end = s.m.bin(c, Bin::Shl, next, sixteen_bits);
    let end = s.m.bin(c, Bin::Sub, end, skew);
    // UMin (as `dx.op.binary`).
    let hi = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[end, size]);
    let (fifteen, not_fifteen) = (k(&mut s, 15), k(&mut s, !15));
    let lo = s.m.bin(c, Bin::And, lo, not_fifteen);
    let hi = s.m.bin(c, Bin::Add, hi, fifteen);
    let hi = s.m.bin(c, Bin::And, hi, not_fifteen);
    let slot_bytes = k(&mut s, CARD_GATHER_SLOT);
    let to_base = s.m.bin(c, Bin::Mul, slot, slot_bytes);
    let at_first = s.m.bin(c, Bin::Shl, thread, four);
    let at_first = s.m.bin(c, Bin::Add, lo, at_first);
    s.m.terminate(c, Term::Br(head));

    // Each thread its 16 bytes, a group's width apart.
    let at = s.m.phi(head, i32t);
    let more = s.m.cmp(head, pred::IULT, at, hi);
    s.m.terminate(head, Term::CondBr(more, body, exit));
    let loaded = s.op(body, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[now, at, iu, all, align]);
    let words: [V; 4] = std::array::from_fn(|n| s.m.extract(body, loaded, n as u32));
    let within = s.m.bin(body, Bin::Sub, at, lo);
    let to = s.m.bin(body, Bin::Add, to_base, within);
    let args = [out, to, iu, words[0], words[1], words[2], words[3], all, align];
    s.op(body, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    let step = k(&mut s, 16 * CARD_GATHER_THREADS);
    let at_next = s.m.bin(body, Bin::Add, at, step);
    s.m.terminate(body, Term::Br(head));
    s.m.set_phi(at, vec![(at_first, pre), (at_next, body)]);
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The indirect argument clamp: each thread copies one record of the
/// title's arguments into the host's scratch buffer, its counts bounded
/// and charged to the list's budget, as `indirect.rs`'s `SOURCE` (which
/// says why); kinds 0 and 1 draws, 2 dispatches, others mesh dispatches.
/// Records cut or left empty are counted by why ([`CLAMP_NOTES`]), and
/// records with a zero dimension beside one that is not, which
/// [`CLAMP_WHOLE`] writes wholly empty ([`CLAMP_ZERO_NOTES`]).
///
/// shortcut: the count is read whatever `flags` says (the host binds
/// the source records there when there is no count buffer), and used only
/// when its bit is set.
pub fn clamp_cs() -> Vec<u8> {
    clamp_for(false, false)
}

/// The clamp of [`clamp_cs`] that also takes, with [`CLAMP_FOLD`], each
/// thread's record, its kind, words and place in its run from a table in
/// the count's view (`VICTORY_CLAMP_FOLD=1`: a list prelude's records of
/// many runs, one dispatch). A program of its own, so that without the
/// switch the clamp every list runs is the one it was, word for word.
pub fn clamp_fold_cs() -> Vec<u8> {
    clamp_for(true, false)
}

/// [`clamp_fold_cs`] that charges the list's budget once a wave, not once
/// a record (`VICTORY_CLAMP_WAVE=1`): waves of [`CLAMP_WAVE_LANES`]; each
/// lane's cost, its sum with the costs of the lanes before it and the
/// wave's sum are wave operations, done where every running lane is (before
/// any branch on the kind or the cost); the wave's first lane alone reads
/// budget word 0 and runs the compare-and-swap loop for the wave's sum,
/// saturating at the budget as each record did; each lane's record fits if
/// its sum up to it is at most what the budget had left (`upto <= full -
/// before`: a compare, never `before + upto`, so nothing wraps). That is
/// the decision lanes charging one after the other in lane order make, so
/// the budget, the records left empty and the words written are theirs.
/// The mesh diagnostics, the notes, the records left empty and the tally
/// are summed (or their largest taken) over the wave and added by the
/// first lane too: they share the budget word's cache line. The words from
/// [`CLAMP_WAVE_AT`] count what it did.
///
/// A lane that did not see the first lane's charge (it never should: the
/// lanes meet again after the first lane's branch) reads the budget as
/// spent, and its record runs empty: the cap is never loosened. Such a
/// part of a wave counts itself in the wave words' last and its records in
/// the records left empty, so it cannot pass unseen.
pub fn clamp_fold_wave_cs() -> Vec<u8> {
    clamp_for(true, true)
}

/// [`clamp_cs`] (with `fold` [`clamp_fold_cs`], with `wave` too
/// [`clamp_fold_wave_cs`]) whose mesh dispatch records count by their first
/// word alone (`VICTORY_MESH_X=1`): a record that asks for x groups, x
/// from 1 to 65,535, runs as x by 1 by 1 whatever its other two counts
/// hold, as the title's direct mesh dispatches always have
/// (`victory-gpu`'s `dispatch_mesh`). The title's terrain tessellation
/// writes its records (n, 0, 0); multiplied out they ran nothing, and with
/// [`CLAMP_WHOLE`] were written (0, 0, 0).
///
/// Nothing else differs from the clamp it is made from: draw and dispatch
/// records, a mesh record of 0 groups in x (counted, and with
/// [`CLAMP_WHOLE`] written wholly empty, as before), one left empty as
/// unfilled (ahead past 65,535 groups, strict past 2^22), the cut to
/// 65,535 groups, the charge (128 a group, so x by 1 by 1 charges what an
/// (x, 1, 1) record did: at most 65,535 * 128, under 2^23) and the
/// budget. A record that asks for more than 65,535 groups beside a 0 in y
/// or z is not the rule's either: it runs nothing, as without the rule
/// (counted as a zero dimension, and with [`CLAMP_WHOLE`] written wholly
/// empty). Such an x is no count the title wrote for its terrain, and the
/// rule would make of it the largest mesh launch there is, 65,535 groups
/// reading through whatever lies beside it. The records the rule changed
/// (a 0 in y or z beside an x that runs) are counted in
/// [`CLAMP_MESH_X_AT`] in place of their other note. Programs of their
/// own, so that without the switch every clamp is the one it was, word for
/// word.
///
/// The rule is revictory's (crates/victory-gpu/src/indirect.rs `one_dim`,
/// f165475) and mandy's (d3d12/crates/leonida-gpu/src/indirect/batch.rs,
/// 0eab02a8b), written afresh here; both leave a record past 65,535 groups
/// empty before it, whatever the list.
pub fn clamp_mesh_x_cs(fold: bool, wave: bool) -> Vec<u8> {
    clamp_shader_as(fold, wave, true).finish()
}

/// [`clamp_cs`] (with `fold` [`clamp_fold_cs`], with `wave` too
/// [`clamp_fold_wave_cs`]; with `mesh_x` those of [`clamp_mesh_x_cs`])
/// that runs a dispatch record of one row whole past 65,535 groups
/// (`VICTORY_DISPATCH_SPLIT=1`, and only where the host names 2^20 groups
/// or more as the widest row it runs: `victory-gpu`'s
/// `indirect::dispatch_whole`). A record (x, 1, 1) with x from 65,536 to
/// [`CLAMP_WIDE_MOST`] is written as asked, where the clamp it is made
/// from cuts it to (65535, 1, 1): the title's tile lists are such records
/// (one group a tile of the picture, 67,440 and more at 2560x1440), and
/// cut, the last tiles of the list, the lowest of the picture, got no
/// final gather. Nothing is split and no program is told an offset: the
/// host runs the row as the console does, each group once under its own
/// number, so it is exact for any program.
///
/// Nothing else differs: draw and mesh dispatch records; a dispatch
/// record with another count than 1 in y or z (cut to 65,535 a dimension
/// as before, 2^20 groups in all), one of more than [`CLAMP_WIDE_MOST`]
/// groups in x (cut to 65,535 as before; strict, past 2^22, left empty as
/// before), the zero dimension's rule, the charge of 64 a group (a whole
/// row charges what it runs: at most 2^26, what a record of 65,535 by 16
/// charges today) and the list's budget, which leaves a record it has no
/// room for empty as before. The records the rule changed are counted in
/// [`CLAMP_WIDE_AT`] in place of their other note. Programs of their own,
/// so that without the switch every clamp is the one it was, word for
/// word.
///
/// The others give the card what the title asks too, where the card runs
/// it: revictory and foxhound an AMD card (`widest` in their
/// crates/victory-gpu/src/indirect.rs; revictory 1e9d2a8, foxhound
/// 4000506), mandy any card that runs a probe dispatch of 2^20 groups
/// whole (d3d12/crates/leonida-gpu/src/indirect.rs `runs_wide`,
/// 95daf52a0). Written afresh here, on what the host names instead of a
/// probe.
pub fn clamp_wide_cs(fold: bool, wave: bool, mesh_x: bool) -> Vec<u8> {
    clamp_shader_with(fold, wave, mesh_x, true).finish()
}

/// [`clamp_cs`], or with `fold` [`clamp_fold_cs`], with `wave` too
/// [`clamp_fold_wave_cs`].
fn clamp_for(fold: bool, wave: bool) -> Vec<u8> {
    clamp_shader(fold, wave).finish()
}

/// The shader of [`clamp_for`], not yet finished (tests run its module).
fn clamp_shader(fold: bool, wave: bool) -> Shader {
    clamp_shader_as(fold, wave, false)
}

/// [`clamp_shader`], or with `mesh_x` the shader of [`clamp_mesh_x_cs`]:
/// the same but for the mesh records' rule and its count.
fn clamp_shader_as(fold: bool, wave: bool, mesh_x: bool) -> Shader {
    clamp_shader_with(fold, wave, mesh_x, false)
}

/// [`clamp_shader_as`], or with `rows` the shader of [`clamp_wide_cs`]:
/// the same but for the one-row dispatch records' rule and its count.
fn clamp_shader_with(fold: bool, wave: bool, mesh_x: bool, rows: bool) -> Shader {
    const GROUPS: u32 = 1 << 20;
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    if wave {
        s.wave_size = Some(CLAMP_WAVE_LANES);
        s.flags |= super::shader::flags::WAVE_OPS;
    }
    s.user_data = CLAMP_RECORD_DWORDS;
    let user = s.user_data_handle();
    let [kind, stride, records, args_offset] = constants(&mut s, user, 0);
    let [flags, count_offset, _, _] = constants(&mut s, user, 1);
    let src = s.root_srv_handle(CLAMP_SOURCE);
    let count_buf = s.root_srv_handle(CLAMP_COUNT);
    let dst = s.root_uav_handle(CLAMP_DEST);
    let budget = s.root_uav_handle(CLAMP_BUDGET);
    let (i32t, i1, void) = (s.t.i32, s.t.i1, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (iu, align) = (s.m.undef(i32t), k(&mut s, 4));
    let mask = |s: &mut Shader, n: u8| s.m.i8(n);
    let umin = |s: &mut Shader, c: usize, a: V, b: V| s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[a, b]);
    let umax = |s: &mut Shader, c: usize, a: V, b: V| s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[a, b]);
    let flag = |s: &mut Shader, c: usize, word: V, bit: u32| {
        let (bit, zero) = (s.m.i32(bit), s.m.i32(0));
        let set = s.m.bin(c, Bin::And, word, bit);
        s.m.cmp(c, pred::NE, set, zero)
    };
    let (zero, one, two, three) = (k(&mut s, 0), k(&mut s, 1), k(&mut s, 2), k(&mut s, 3));
    let x = s.m.i32(0);
    let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[x]);

    let blocks: [usize; 14] = std::array::from_fn(|_| s.m.new_block());
    let [work, mesh, noting, noted, charge, start, head, cas, judged, emptied, write, copy_head, copy_body, exit] =
        blocks;

    // The records that run: `min(records, count)` with a count.
    let counted = flag(&mut s, b, flags, 1);
    let not_three = k(&mut s, !3);
    let at = s.m.bin(b, Bin::And, count_offset, not_three);
    let m1 = mask(&mut s, 1);
    let count = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[count_buf, at, iu, m1, align]);
    let count = s.m.extract(b, count, 0);
    let fewer = umin(&mut s, b, records, count);
    let runs = s.m.select(b, counted, fewer, records);
    let past = s.m.cmp(b, pred::IUGE, id, runs);
    s.m.terminate(b, Term::CondBr(past, exit, work));

    // The record and its three variants.
    let c = work;
    let ahead = flag(&mut s, c, flags, 2);
    let plain_words = s.m.bin(c, Bin::LShr, stride, two);
    let first_word = s.m.bin(c, Bin::LShr, args_offset, two);
    let offset = s.m.bin(c, Bin::Mul, id, plain_words);
    let plain_src = s.m.bin(c, Bin::Add, first_word, offset);
    let (words, src_at, dst_at, kind, lane) = if fold {
        // Folded (CLAMP_FOLD): the record's words from the table, in the
        // count's view from the count's offset. Each word is read at the
        // count's own word when not folded (read above already), so no
        // load goes past what the host bound there.
        let folded = flag(&mut s, c, flags, CLAMP_FOLD);
        let k16 = k(&mut s, 4 * CLAMP_FOLD_DWORDS);
        let entry = s.m.bin(c, Bin::Mul, id, k16);
        let entry = s.m.bin(c, Bin::Add, at, entry);
        let e: [V; 4] = std::array::from_fn(|n| {
            let word = s.m.i32(4 * n as u32);
            let from = s.m.bin(c, Bin::Add, entry, word);
            let from = s.m.select(c, folded, from, at);
            let m1 = s.m.i8(1);
            let value = s.op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[count_buf, from, iu, m1, align]);
            s.m.extract(c, value, 0)
        });
        let lane_shift = k(&mut s, CLAMP_FOLD_LANE_SHIFT);
        let words_mask = k(&mut s, (1 << CLAMP_FOLD_LANE_SHIFT) - 1);
        let table_words = s.m.bin(c, Bin::And, e[3], words_mask);
        let table_lane = s.m.bin(c, Bin::LShr, e[3], lane_shift);
        (
            s.m.select(c, folded, table_words, plain_words),
            s.m.select(c, folded, e[0], plain_src),
            s.m.select(c, folded, e[1], offset),
            s.m.select(c, folded, e[2], kind),
            s.m.select(c, folded, table_lane, id),
        )
    } else {
        (plain_words, plain_src, offset, kind, id)
    };
    let src_byte = s.m.bin(c, Bin::Shl, src_at, two);
    let dst_byte = s.m.bin(c, Bin::Shl, dst_at, two);
    let m7 = mask(&mut s, 7);
    let asked = s.op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[src, src_byte, iu, m7, align]);
    let a: [V; 3] = std::array::from_fn(|n| s.m.extract(c, asked, n as u32));
    // Draws: vertex or index count, then instances.
    let (vertices, instances) = (k(&mut s, 1 << 24), k(&mut s, 1 << 26));
    let big_x = s.m.cmp(c, pred::IUGT, a[0], vertices);
    let big_y = s.m.cmp(c, pred::IUGT, a[1], vertices);
    let big = s.m.bin(c, Bin::Or, big_x, big_y);
    // Strict (bit 3): the rules for records ahead hold for any record.
    let strict = flag(&mut s, c, flags, CLAMP_STRICT);
    let loose = s.m.bin(c, Bin::Or, ahead, strict);
    let empty_big = s.m.bin(c, Bin::And, loose, big);
    // Ahead, past the window's first record, one that would need its
    // instances cut is a slot the title keeps other words in (bit 2).
    let asked_count = umin(&mut s, c, a[0], vertices);
    let asked_per = umax(&mut s, c, asked_count, one);
    let asked_most = s.m.bin(c, Bin::UDiv, instances, asked_per);
    let cut_y = s.m.cmp(c, pred::IUGT, a[1], asked_most);
    let fresh = flag(&mut s, c, flags, CLAMP_POOL);
    let tail = s.m.cmp(c, pred::NE, lane, zero);
    let pool = s.m.bin(c, Bin::And, ahead, fresh);
    let pool = s.m.bin(c, Bin::And, pool, tail);
    let pool = s.m.bin(c, Bin::Or, pool, strict);
    let pool = s.m.bin(c, Bin::And, pool, cut_y);
    let empty = s.m.bin(c, Bin::Or, empty_big, pool);
    let cut = s.m.bin(c, Bin::Or, big_x, cut_y);
    let (n3, n4, n5) = (k(&mut s, 3), k(&mut s, 4), k(&mut s, 5));
    let draw_note = s.m.select(c, cut, n5, zero);
    let draw_note = s.m.select(c, pool, n4, draw_note);
    let draw_note = s.m.select(c, empty_big, n3, draw_note);
    let d0 = s.m.select(c, empty, zero, a[0]);
    let d1 = s.m.select(c, empty, zero, a[1]);
    let draw_count = umin(&mut s, c, d0, vertices);
    let per = umax(&mut s, c, draw_count, one);
    let most = s.m.bin(c, Bin::UDiv, instances, per);
    let draw_instances = umin(&mut s, c, d1, most);
    let draw_cost = s.m.bin(c, Bin::Mul, draw_count, draw_instances);
    // Dispatches: 65,535 groups a dimension, GROUPS in all.
    let dimension = k(&mut s, 65535);
    let g: [V; 3] = std::array::from_fn(|n| umin(&mut s, c, a[n], dimension));
    // One row past 65,535 groups, whole ([`clamp_wide_cs`]): before the
    // bound of the groups in all, which such a row is within.
    let (g, row) = if rows {
        let (g, row) = one_row(&mut s, c, a, g);
        (g, Some(row))
    } else {
        (g, None)
    };
    let z = umax(&mut s, c, g[2], one);
    let groups = k(&mut s, GROUPS);
    let most = s.m.bin(c, Bin::UDiv, groups, z);
    let xy = s.m.bin(c, Bin::Mul, g[0], g[1]);
    let flat = s.m.cmp(c, pred::NE, g[2], zero);
    let over_groups = s.m.cmp(c, pred::IUGT, xy, most);
    let too_many = s.m.bin(c, Bin::And, flat, over_groups);
    let g: [V; 3] = std::array::from_fn(|n| s.m.select(c, too_many, zero, g[n]));
    let wide: [V; 3] = std::array::from_fn(|n| s.m.cmp(c, pred::IUGT, a[n], dimension));
    let wide_xy = s.m.bin(c, Bin::Or, wide[0], wide[1]);
    let wide = s.m.bin(c, Bin::Or, wide_xy, wide[2]);
    // Strict, a dispatch past 2^22 a dimension is left empty, not cut.
    let far = k(&mut s, 1 << 22);
    let far: [V; 3] = std::array::from_fn(|n| s.m.cmp(c, pred::IUGT, a[n], far));
    let far_xy = s.m.bin(c, Bin::Or, far[0], far[1]);
    let far = s.m.bin(c, Bin::Or, far_xy, far[2]);
    let wide_empty = s.m.bin(c, Bin::And, strict, far);
    let g: [V; 3] = std::array::from_fn(|n| s.m.select(c, wide_empty, zero, g[n]));
    let (n6, n7) = (k(&mut s, 6), k(&mut s, 7));
    let dispatch_note = s.m.select(c, wide, n6, zero);
    let dispatch_note = s.m.select(c, too_many, n7, dispatch_note);
    let dispatch_note = match row {
        Some(row) => {
            let at = k(&mut s, CLAMP_WIDE_AT as u32);
            s.m.select(c, row, at, dispatch_note)
        }
        None => dispatch_note,
    };
    // A zero count beside one that is not: counted, and with CLAMP_WHOLE
    // written wholly empty (it runs nothing either way).
    let whole = flag(&mut s, c, flags, CLAMP_WHOLE);
    let (g, dispatch_note) = zero_dimension(&mut s, c, g, whole, dispatch_note, CLAMP_ZERO_AT as u32);
    let xy = s.m.bin(c, Bin::Mul, g[0], g[1]);
    let xyz = s.m.bin(c, Bin::Mul, xy, g[2]);
    let k64 = k(&mut s, 64);
    let dispatch_cost = s.m.bin(c, Bin::Mul, xyz, k64);
    // Mesh dispatches: one-dimensional; ahead of its draw a record over the
    // most a dispatch runs is a slot the title has not filled.
    // Strict, past 2^22 in any list.
    let unfilled = s.m.cmp(c, pred::IUGT, a[0], dimension);
    let unfilled = s.m.bin(c, Bin::And, ahead, unfilled);
    let far_mesh = k(&mut s, 1 << 22);
    let far_mesh = s.m.cmp(c, pred::IUGT, a[0], far_mesh);
    let far_mesh = s.m.bin(c, Bin::And, strict, far_mesh);
    let unfilled = s.m.bin(c, Bin::Or, unfilled, far_mesh);
    let asked_mesh: [V; 3] = std::array::from_fn(|n| s.m.select(c, unfilled, zero, a[n]));
    let mg = [
        umin(&mut s, c, asked_mesh[0], dimension),
        umin(&mut s, c, asked_mesh[1], one),
        umin(&mut s, c, asked_mesh[2], one),
    ];
    let mesh_wide = s.m.cmp(c, pred::IUGT, a[0], dimension);
    let tall = [1, 2].map(|n| s.m.cmp(c, pred::IUGT, a[n], one));
    let mesh_cut = s.m.bin(c, Bin::Or, mesh_wide, tall[0]);
    let mesh_cut = s.m.bin(c, Bin::Or, mesh_cut, tall[1]);
    let (n8, n9) = (k(&mut s, 8), k(&mut s, 9));
    let mesh_note = s.m.select(c, mesh_cut, n9, zero);
    let mesh_note = s.m.select(c, unfilled, n8, mesh_note);
    // By x alone ([`clamp_mesh_x_cs`]): before the zero dimension's rule,
    // which then finds a record of 0 groups in x, or one that asks for
    // more than 65,535 beside a 0 in y or z.
    let (mg, mesh_note) = if mesh_x { x_alone(&mut s, c, a[0], mg, mesh_note) } else { (mg, mesh_note) };
    let (mg, mesh_note) = zero_dimension(&mut s, c, mg, whole, mesh_note, CLAMP_ZERO_AT as u32 + 2);
    let xy = s.m.bin(c, Bin::Mul, mg[0], mg[1]);
    let xyz = s.m.bin(c, Bin::Mul, xy, mg[2]);
    let k128 = k(&mut s, 128);
    let mesh_cost = s.m.bin(c, Bin::Mul, xyz, k128);
    let is_draw = s.m.cmp(c, pred::IULE, kind, one);
    let is_dispatch = s.m.cmp(c, pred::EQ, kind, two);
    let other = s.m.select(c, is_dispatch, dispatch_cost, mesh_cost);
    let cost = s.m.select(c, is_draw, draw_cost, other);
    let other = s.m.select(c, is_dispatch, dispatch_note, mesh_note);
    let note = s.m.select(c, is_draw, draw_note, other);
    let out: [V; 3] = std::array::from_fn(|n| {
        let other = s.m.select(c, is_dispatch, g[n], mg[n]);
        let drawn = [draw_count, draw_instances, a[2]][n];
        s.m.select(c, is_draw, drawn, other)
    });
    // The tally's slot: draws 0, dispatches 1, mesh dispatches 2.
    let tally_on = flag(&mut s, c, flags, CLAMP_TALLY);
    // The list's budget: 2^power, the power in the flags (0: the default).
    let budget_shift = k(&mut s, CLAMP_BUDGET_SHIFT);
    let power = s.m.bin(c, Bin::LShr, flags, budget_shift);
    let power_mask = k(&mut s, (1 << CLAMP_BUDGET_BITS) - 1);
    let power = s.m.bin(c, Bin::And, power, power_mask);
    let no_power = s.m.cmp(c, pred::EQ, power, zero);
    let default_power = k(&mut s, CLAMP_BUDGET_POWER);
    let power = s.m.select(c, no_power, default_power, power);
    let full = s.m.bin(c, Bin::Shl, one, power);
    let slot = s.m.select(c, is_dispatch, one, two);
    let slot = s.m.select(c, is_draw, zero, slot);
    let either = s.m.bin(c, Bin::Or, is_draw, is_dispatch);
    let over_p = if wave {
        clamp_wave_tail(
            &mut s,
            WaveTail {
                work: c,
                blocks: [mesh, noting, noted, charge, start, head, cas, judged, emptied, write],
                budget,
                cost,
                note,
                slot,
                kind,
                is_draw,
                mesh_asked: asked_mesh[0],
                drawn: [draw_count, draw_instances],
                full,
                tally_on,
                mesh_x,
                rows,
            },
        )
    } else {
        s.m.terminate(c, Term::CondBr(either, noting, mesh));

        // Diagnostics, in the budget buffer's next words: the largest group
        // count a mesh record asked for, and the groups asked in all.
        let (umax_op, add_op, eight) = (k(&mut s, 7), k(&mut s, 0), k(&mut s, 8));
        s.op(mesh, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, umax_op, align, iu, iu, asked_mesh[0]]);
        let asked_all = umin(&mut s, mesh, asked_mesh[0], vertices);
        s.op(mesh, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, add_op, eight, iu, iu, asked_all]);
        s.m.terminate(mesh, Term::Br(noting));

        // Why the record was cut or left empty, counted in the word `note`.
        let noted_any = s.m.cmp(noting, pred::NE, note, zero);
        s.m.terminate(noting, Term::CondBr(noted_any, noted, charge));
        let note_byte = s.m.bin(noted, Bin::Shl, note, two);
        s.op(noted, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, add_op, note_byte, iu, iu, one]);
        s.m.terminate(noted, Term::Br(charge));

        // The charge, saturating at the budget; then, with the tally on and
        // the record charged (not left empty by a spent budget), what it
        // charged, by kind.
        let (tally_check, tally, tally_draw) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let costs = s.m.cmp(charge, pred::NE, cost, zero);
        s.m.terminate(charge, Term::CondBr(costs, start, write));
        s.m.terminate(tally_check, Term::CondBr(tally_on, tally, write));
        let at = |s: &mut Shader, b: usize, first: u32| {
            let first = s.m.i32(first);
            let word = s.m.bin(b, Bin::Add, first, slot);
            let two = s.m.i32(2);
            s.m.bin(b, Bin::Shl, word, two)
        };
        let records_at = at(&mut s, tally, CLAMP_TALLY_AT as u32);
        s.op(tally, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, add_op, records_at, iu, iu, one]);
        let largest_at = at(&mut s, tally, CLAMP_TALLY_AT as u32 + 3);
        s.op(tally, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, umax_op, largest_at, iu, iu, cost]);
        // What the list's charged records charge in all is at most the budget:
        // the sum fits 32 bits.
        let work_at = at(&mut s, tally, CLAMP_TALLY_AT as u32 + 6);
        s.op(tally, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, add_op, work_at, iu, iu, cost]);
        s.m.terminate(tally, Term::CondBr(is_draw, tally_draw, write));
        let count_at = k(&mut s, 4 * (CLAMP_TALLY_AT as u32 + 9));
        let instances_at = k(&mut s, 4 * (CLAMP_TALLY_AT as u32 + 10));
        s.op(tally_draw, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, umax_op, count_at, iu, iu, draw_count]);
        s.op(tally_draw, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, umax_op, instances_at, iu, iu, draw_instances]);
        s.m.terminate(tally_draw, Term::Br(write));
        let or_op = k(&mut s, 2);
        let before0 = s.op(start, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, or_op, zero, iu, iu, zero]);
        s.m.terminate(start, Term::Br(head));
        let before = s.m.phi(head, i32t);
        let under = s.m.cmp(head, pred::IULT, before, full);
        s.m.terminate(head, Term::CondBr(under, cas, judged));
        let left = s.m.bin(cas, Bin::Sub, full, before);
        let fills = s.m.cmp(cas, pred::IULE, left, cost);
        let sum = s.m.bin(cas, Bin::Add, before, cost);
        let next = s.m.select(cas, fills, full, sum);
        let prev = s.op(cas, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, &[budget, zero, iu, iu, before, next]);
        let won = s.m.cmp(cas, pred::EQ, prev, before);
        s.m.terminate(cas, Term::CondBr(won, judged, head));
        s.m.set_phi(before, vec![(before0, start), (prev, cas)]);
        let spent = s.m.cmp(judged, pred::IUGE, before, full);
        let left = s.m.bin(judged, Bin::Sub, full, before);
        let short = s.m.cmp(judged, pred::IULT, left, cost);
        let over = s.m.bin(judged, Bin::Or, spent, short);
        s.m.terminate(judged, Term::CondBr(over, emptied, tally_check));
        // Records a spent budget left empty: the last of the notes' words.
        let emptied_byte = k(&mut s, 4 * (CLAMP_WORDS as u32 - 1));
        s.op(emptied, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, add_op, emptied_byte, iu, iu, one]);
        s.m.terminate(emptied, Term::Br(write));

        // The clamped words; past the budget the record runs empty (a draw's
        // third word is the title's).
        let no = s.m.bool(false);
        let over_p = s.m.phi(write, i1);
        s.m.set_phi(
            over_p,
            vec![(no, charge), (over, emptied), (no, tally_check), (no, tally), (no, tally_draw)],
        );
        over_p
    };
    let mut v: [V; 3] = std::array::from_fn(|n| s.m.select(write, over_p, zero, out[n]));
    v[2] = s.m.select(write, is_draw, a[2], v[2]);
    let args = [dst, dst_byte, iu, v[0], v[1], v[2], iu, m7, align];
    s.op(write, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(write, Term::Br(copy_head));

    // The rest of the record as it is.
    let word = s.m.phi(copy_head, i32t);
    let more = s.m.cmp(copy_head, pred::IULT, word, words);
    s.m.terminate(copy_head, Term::CondBr(more, copy_body, exit));
    let c = copy_body;
    let from = s.m.bin(c, Bin::Add, src_at, word);
    let from = s.m.bin(c, Bin::Shl, from, two);
    let value = s.op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[src, from, iu, m1, align]);
    let value = s.m.extract(c, value, 0);
    let to = s.m.bin(c, Bin::Add, dst_at, word);
    let to = s.m.bin(c, Bin::Shl, to, two);
    let args = [dst, to, iu, value, iu, iu, iu, m1, align];
    s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    let word_next = s.m.bin(c, Bin::Add, word, one);
    s.m.terminate(c, Term::Br(copy_head));
    s.m.set_phi(word, vec![(three, write), (word_next, copy_body)]);
    s.m.terminate(exit, Term::Ret);
    s
}

/// [`clamp_shader`]'s rule for a record's bounded group counts `g`, in
/// block `c` ([`CLAMP_ZERO_NOTES`]): a 0 in x beside a y or z that is not
/// is noted in word `at`, an x that is not 0 beside a 0 in y or z in word
/// `at + 1`, either in place of `note`; with `whole` ([`CLAMP_WHOLE`]) the
/// counts of such a record are (0, 0, 0). Other records keep their counts
/// and note.
///
/// ```hlsl
/// if (g.x == 0 && (g.y | g.z) != 0) note = at;
/// else if (g.x != 0 && (g.y == 0 || g.z == 0)) note = at + 1;
/// if (whole && (note == at || note == at + 1)) g = uint3(0, 0, 0);
/// ```
fn zero_dimension(s: &mut Shader, c: usize, g: [V; 3], whole: V, note: V, at: u32) -> ([V; 3], V) {
    let zero = s.m.i32(0);
    let none: [V; 3] = std::array::from_fn(|n| s.m.cmp(c, pred::EQ, g[n], zero));
    let yz = s.m.bin(c, Bin::Or, g[1], g[2]);
    let some_yz = s.m.cmp(c, pred::NE, yz, zero);
    let first = s.m.bin(c, Bin::And, none[0], some_yz);
    let low = s.m.bin(c, Bin::Or, none[1], none[2]);
    let some_x = s.m.cmp(c, pred::NE, g[0], zero);
    let later = s.m.bin(c, Bin::And, some_x, low);
    let (in_x, in_yz) = (s.m.i32(at), s.m.i32(at + 1));
    let note = s.m.select(c, later, in_yz, note);
    let note = s.m.select(c, first, in_x, note);
    let partial = s.m.bin(c, Bin::Or, first, later);
    let empty = s.m.bin(c, Bin::And, whole, partial);
    (g.map(|v| s.m.select(c, empty, zero, v)), note)
}

/// [`clamp_mesh_x_cs`]'s rule for a mesh record that asks for `asked_x`
/// groups, whose bounded group counts are `g` (x at most 65,535 and 0 if
/// the record was left empty, y and z at most 1), in block `c`: with an x
/// that is not 0 and that the record itself asked for (not one cut to
/// 65,535) the record runs as x by 1 by 1, and one that had a 0 in y or z
/// is noted in word [`CLAMP_MESH_X_AT`] in place of `note`. A record of 0
/// groups in x, and one that asked for more than 65,535, keep their counts
/// and note (for [`zero_dimension`]).
///
/// ```hlsl
/// if (g.x != 0 && asked_x <= 65535) {
///     if (g.y == 0 || g.z == 0) note = 15;
///     g = uint3(g.x, 1, 1);
/// }
/// ```
fn x_alone(s: &mut Shader, c: usize, asked_x: V, g: [V; 3], note: V) -> ([V; 3], V) {
    let (zero, one, dimension) = (s.m.i32(0), s.m.i32(1), s.m.i32(65535));
    let some_x = s.m.cmp(c, pred::NE, g[0], zero);
    let within = s.m.cmp(c, pred::IULE, asked_x, dimension);
    let some_x = s.m.bin(c, Bin::And, some_x, within);
    let none_y = s.m.cmp(c, pred::EQ, g[1], zero);
    let none_z = s.m.cmp(c, pred::EQ, g[2], zero);
    let flat = s.m.bin(c, Bin::Or, none_y, none_z);
    let changed = s.m.bin(c, Bin::And, some_x, flat);
    let at = s.m.i32(CLAMP_MESH_X_AT as u32);
    let note = s.m.select(c, changed, at, note);
    ([g[0], s.m.select(c, some_x, one, g[1]), s.m.select(c, some_x, one, g[2])], note)
}

/// [`clamp_wide_cs`]'s rule for a dispatch record that asks for `a`,
/// whose counts bounded to 65,535 a dimension are `g`, in block `c`: a
/// record of one row (1 in y and in z) of 65,536 to [`CLAMP_WIDE_MOST`]
/// groups keeps the x it asks for. The counts, and whether the record is
/// such a row (noted then in word [`CLAMP_WIDE_AT`]). Other records keep
/// their bounded counts.
///
/// ```hlsl
/// bool row = a.y == 1 && a.z == 1 && a.x > 65535 && a.x <= (1 << 20);
/// if (row) g = uint3(a.x, 1, 1);   // g.y and g.z are 1 already
/// ```
fn one_row(s: &mut Shader, c: usize, a: [V; 3], g: [V; 3]) -> ([V; 3], V) {
    let (one, dimension, most) = (s.m.i32(1), s.m.i32(65535), s.m.i32(CLAMP_WIDE_MOST));
    let flat_y = s.m.cmp(c, pred::EQ, a[1], one);
    let flat_z = s.m.cmp(c, pred::EQ, a[2], one);
    let flat = s.m.bin(c, Bin::And, flat_y, flat_z);
    let past = s.m.cmp(c, pred::IUGT, a[0], dimension);
    let within = s.m.cmp(c, pred::IULE, a[0], most);
    let wide = s.m.bin(c, Bin::And, past, within);
    let row = s.m.bin(c, Bin::And, flat, wide);
    ([s.m.select(c, row, a[0], g[0]), g[1], g[2]], row)
}

/// What [`clamp_wave_tail`] takes from [`clamp_shader`]: the block the
/// record was read and bounded in (not yet ended), the blocks it ends in
/// (`mesh`, `noting`, `noted`, `charge`, `start`, `head`, `cas`,
/// `judged`, `emptied`, then `write`, where the clamped words are
/// stored), the budget's view, and the record's cost, note word, tally
/// slot, kind, draw or not, mesh groups asked (0 when left empty), the
/// draw's count and instances, the budget and whether to tally.
struct WaveTail {
    work: usize,
    blocks: [usize; 10],
    budget: V,
    cost: V,
    note: V,
    slot: V,
    kind: V,
    is_draw: V,
    mesh_asked: V,
    drawn: [V; 2],
    full: V,
    tally_on: V,
    /// Whether the record's note may be [`CLAMP_MESH_X_AT`]
    /// ([`clamp_mesh_x_cs`]): summed over the wave as the others.
    mesh_x: bool,
    /// Whether the record's note may be [`CLAMP_WIDE_AT`]
    /// ([`clamp_wide_cs`]): summed over the wave as the others.
    rows: bool,
}

/// The charge of [`clamp_fold_wave_cs`], once a wave, from the end of the
/// record's block to the block that stores it: whether the record runs
/// empty (a spent budget).
///
/// ```hlsl
/// // Before any branch, in every running lane:
/// uint total = WaveActiveSum(cost), upto = WavePrefixSum(cost) + cost;
/// uint charging = WaveActiveSum(cost != 0 ? 1 : 0);   // and the mesh, note sums
/// uint seen = full;
/// if (WaveIsFirstLane()) {
///     // mesh: InterlockedMax(budget[1], ...), InterlockedAdd(budget[2], ...)
///     // notes: InterlockedAdd(budget[n], count of lanes noting n), n 3 to 9 and
///     // the zero dimension's (CLAMP_ZERO_AT on)
///     if (total != 0) {
///         uint before;
///         InterlockedOr(budget[0], 0, before);
///         while (before < full) {   // the CAS loop of one record, for the wave's sum
///             uint next = (full - before <= total) ? full : (before + total);
///             uint prev;
///             InterlockedCompareExchange(budget[0], before, next, prev);
///             if (prev == before) break;
///             before = prev;
///         }
///         InterlockedAdd(budget[11], 1u); InterlockedAdd(budget[12], charging);
///         seen = before;
///     }
/// }
/// uint before = WaveReadLaneFirst(seen);
/// bool over = cost != 0 && (before >= full || full - before < upto);
/// // emptied, tally: summed (largest taken) over the wave, added by the
/// // first lane here; if that is not the first lane above (the lanes did
/// // not meet again), it also adds 1 to budget[14]
/// ```
fn clamp_wave_tail(s: &mut Shader, w: WaveTail) -> V {
    let [mesh, noting, noted, charge, start, head, cas, judged, emptied, write] = w.blocks;
    let (c, budget, cost, full) = (w.work, w.budget, w.cost, w.full);
    let (i32t, i1) = (s.t.i32, s.t.i1);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (zero, one, two) = (k(s, 0), k(s, 1), k(s, 2));
    let iu = s.m.undef(i32t);
    let (sum_op, max_op, unsigned) = (s.m.i8(0), s.m.i8(3), s.m.i8(1));
    let active = |s: &mut Shader, b: usize, v: V, op: V| s.op(b, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[v, op, unsigned]);
    // Lanes where `b` holds, as a sum (one wave operation, as the gather's).
    let lanes = |s: &mut Shader, at: usize, b: V| {
        let (one, zero) = (s.m.i32(1), s.m.i32(0));
        let n = s.m.select(at, b, one, zero);
        active(s, at, n, sum_op)
    };
    let atomic = |s: &mut Shader, b: usize, op: u32, word: u32, v: V| {
        let (op, byte) = (s.m.i32(op), s.m.i32(4 * word));
        s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, op, byte, iu, iu, v]);
    };
    let (add, umax) = (0, 7);
    // Every running lane, before any branch: the wave's sums. A record
    // charges at most 2^26 and a wave has 32 lanes: no sum wraps.
    let total = active(s, c, cost, sum_op);
    let before_me = s.op(c, "wavePrefixOp.i32", Attr::NoUnwind, i32t, 121, &[cost, sum_op, unsigned]);
    let upto = s.m.bin(c, Bin::Add, before_me, cost);
    let costs = s.m.cmp(c, pred::NE, cost, zero);
    let charging = lanes(s, c, costs);
    let is_mesh = s.m.cmp(c, pred::IUGT, w.kind, two);
    let mesh_x = s.m.select(c, is_mesh, w.mesh_asked, zero);
    let mesh_most = active(s, c, mesh_x, max_op);
    let groups = k(s, 1 << 24);
    let mesh_all = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[mesh_x, groups]);
    let mesh_all = active(s, c, mesh_all, sum_op);
    let meshes = lanes(s, c, is_mesh);
    let notes: Vec<(u32, V)> = (3..CLAMP_WORDS as u32 - 1)
        .chain(CLAMP_ZERO_AT as u32..CLAMP_ALL_WORDS as u32)
        .chain(w.mesh_x.then_some(CLAMP_MESH_X_AT as u32))
        .chain(w.rows.then_some(CLAMP_WIDE_AT as u32))
        .map(|n| {
            let word = s.m.i32(n);
            let noting = s.m.cmp(c, pred::EQ, w.note, word);
            (n, lanes(s, c, noting))
        })
        .collect();
    let lead = s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
    s.m.terminate(c, Term::CondBr(lead, noting, judged));

    // The first lane: the mesh diagnostics and the notes, for the wave.
    let any_mesh = s.m.cmp(noting, pred::NE, meshes, zero);
    s.m.terminate(noting, Term::CondBr(any_mesh, mesh, noted));
    atomic(s, mesh, umax, 1, mesh_most);
    atomic(s, mesh, add, 2, mesh_all);
    s.m.terminate(mesh, Term::Br(noted));
    let mut check = noted;
    for (n, count) in notes {
        let (adding, next) = (s.m.new_block(), s.m.new_block());
        let some = s.m.cmp(check, pred::NE, count, zero);
        s.m.terminate(check, Term::CondBr(some, adding, next));
        atomic(s, adding, add, n, count);
        s.m.terminate(adding, Term::Br(next));
        check = next;
    }
    s.m.terminate(check, Term::Br(charge));

    // The charge of the wave's sum, saturating at the budget, as one
    // record's was.
    let any_cost = s.m.cmp(charge, pred::NE, total, zero);
    s.m.terminate(charge, Term::CondBr(any_cost, start, judged));
    let or_op = k(s, 2);
    let before0 = s.op(start, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[budget, or_op, zero, iu, iu, zero]);
    s.m.terminate(start, Term::Br(head));
    let before = s.m.phi(head, i32t);
    let under = s.m.cmp(head, pred::IULT, before, full);
    s.m.terminate(head, Term::CondBr(under, cas, emptied));
    let left = s.m.bin(cas, Bin::Sub, full, before);
    let fills = s.m.cmp(cas, pred::IULE, left, total);
    let sum = s.m.bin(cas, Bin::Add, before, total);
    let next = s.m.select(cas, fills, full, sum);
    let prev = s.op(cas, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, &[budget, zero, iu, iu, before, next]);
    let won = s.m.cmp(cas, pred::EQ, prev, before);
    s.m.terminate(cas, Term::CondBr(won, emptied, head));
    s.m.set_phi(before, vec![(before0, start), (prev, cas)]);
    // (`emptied` here: the wave charged.)
    atomic(s, emptied, add, CLAMP_WAVE_AT as u32, one);
    atomic(s, emptied, add, CLAMP_WAVE_AT as u32 + 1, charging);
    s.m.terminate(emptied, Term::Br(judged));

    // Every running lane again: the budget before the wave's charge, as
    // its first lane saw it (spent where it charged nothing or for a lane
    // that would not see it), and whether the record fits.
    let seen = s.m.phi(judged, i32t);
    s.m.set_phi(seen, vec![(full, c), (full, charge), (before, emptied)]);
    let before = s.op(judged, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[seen]);
    let spent = s.m.cmp(judged, pred::IUGE, before, full);
    let left = s.m.bin(judged, Bin::Sub, full, before);
    let short = s.m.cmp(judged, pred::IULT, left, upto);
    let over = s.m.bin(judged, Bin::Or, spent, short);
    let over = s.m.bin(judged, Bin::And, costs, over);
    let no = s.m.bool(false);
    let charged = s.m.select(judged, over, no, costs);
    let emptied_n = lanes(s, judged, over);
    let tallies: Vec<[V; 3]> = (0..3)
        .map(|n| {
            let n = s.m.i32(n);
            let of = s.m.cmp(judged, pred::EQ, w.slot, n);
            let kept = s.m.bin(judged, Bin::And, charged, of);
            let records = lanes(s, judged, kept);
            let charge = s.m.select(judged, kept, cost, zero);
            [records, active(s, judged, charge, max_op), active(s, judged, charge, sum_op)]
        })
        .collect();
    let drawn = s.m.bin(judged, Bin::And, charged, w.is_draw);
    let drawn: [V; 2] = w.drawn.map(|v| {
        let v = s.m.select(judged, drawn, v, zero);
        active(s, judged, v, max_op)
    });
    // The first lane here is the wave's first lane where the lanes met
    // again. Where they did not, each part of the wave has a first lane of
    // its own: one that was not the first lane before counts the part (its
    // records were left empty, the budget read as spent) and adds what its
    // part left empty, so the notes' last word shows it.
    let again = s.op(judged, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
    let (first, stray, empty_check, empty_add, tally_check) =
        (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(judged, Term::CondBr(again, first, write));
    s.m.terminate(first, Term::CondBr(lead, empty_check, stray));
    atomic(s, stray, add, CLAMP_WAVE_AT as u32 + 3, one);
    s.m.terminate(stray, Term::Br(empty_check));

    // The first lane: the records left empty, and the tally, for the wave.
    let some = s.m.cmp(empty_check, pred::NE, emptied_n, zero);
    s.m.terminate(empty_check, Term::CondBr(some, empty_add, tally_check));
    atomic(s, empty_add, add, CLAMP_WORDS as u32 - 1, emptied_n);
    atomic(s, empty_add, add, CLAMP_WAVE_AT as u32 + 2, emptied_n);
    s.m.terminate(empty_add, Term::Br(tally_check));
    let mut check = s.m.new_block();
    s.m.terminate(tally_check, Term::CondBr(w.tally_on, check, write));
    for (n, [records, largest, work]) in tallies.into_iter().enumerate() {
        let (adding, next) = (s.m.new_block(), s.m.new_block());
        let some = s.m.cmp(check, pred::NE, records, zero);
        s.m.terminate(check, Term::CondBr(some, adding, next));
        let at = CLAMP_TALLY_AT as u32 + n as u32;
        atomic(s, adding, add, at, records);
        atomic(s, adding, umax, at + 3, largest);
        atomic(s, adding, add, at + 6, work);
        if n == 0 {
            atomic(s, adding, umax, CLAMP_TALLY_AT as u32 + 9, drawn[0]);
            atomic(s, adding, umax, CLAMP_TALLY_AT as u32 + 10, drawn[1]);
        }
        s.m.terminate(adding, Term::Br(next));
        check = next;
    }
    s.m.terminate(check, Term::Br(write));
    over
}

/// R9G9B9E5 bits of colour `v`, computed in block `c`, rounded to nearest
/// as `victory-gpu`'s `ambient.rs` packs (`r9g9b9e5`): the passes of
/// [`ambient_cs`] and [`ambient_gi_apply_cs`] store it.
fn pack_shared(s: &mut Shader, c: usize, v: [V; 3]) -> V {
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let f = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let fmax = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]);
    let fmin = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]);
    let umax = |s: &mut Shader, a: V, b: V| s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[a, b]);
    let umin = |s: &mut Shader, a: V, b: V| s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[a, b]);
    let unary = |s: &mut Shader, op: u32, a: V| s.op(c, "unary.f32", Attr::ReadNone, f32t, op, &[a]);
    let (zero, top) = (f(s, 0.0), f(s, 65408.0));
    let v = v.map(|ch| {
        let ch = fmax(s, ch, zero);
        fmin(s, ch, top)
    });
    let most = fmax(s, v[0], v[1]);
    let most = fmax(s, most, v[2]);
    // floor(log2(most)) + 16, at least 0: from the bits.
    let bits = s.m.cast(c, Cast::Bitcast, most, i32t);
    let (shift, byte) = (k(s, 23), k(s, 0xff));
    let biased = s.m.bin(c, Bin::LShr, bits, shift);
    let biased = s.m.bin(c, Bin::And, biased, byte);
    let low = k(s, 111);
    let e = umax(s, biased, low);
    let e = s.m.bin(c, Bin::Sub, e, low);
    // 2^(24 - e) as a float's bits: (151 - e) << 23.
    let scale_of = |s: &mut Shader, e: V| {
        let top = k(s, 151);
        let x = s.m.bin(c, Bin::Sub, top, e);
        let shift = k(s, 23);
        let x = s.m.bin(c, Bin::Shl, x, shift);
        s.m.cast(c, Cast::Bitcast, x, f32t)
    };
    let scale = scale_of(s, e);
    let half = f(s, 0.5);
    let t = s.m.bin(c, Bin::Mul, most, scale);
    let t = s.m.bin(c, Bin::Add, t, half);
    let t = unary(s, 27, t);
    let wide = f(s, 512.0);
    let bump = s.m.cmp(c, pred::OGE, t, wide);
    let bump = s.m.cast(c, Cast::ZExt, bump, i32t);
    let e = s.m.bin(c, Bin::Add, e, bump);
    let scale = scale_of(s, e);
    let mut out = None;
    for (n, ch) in v.into_iter().enumerate() {
        let t = s.m.bin(c, Bin::Mul, ch, scale);
        let t = s.m.bin(c, Bin::Add, t, half);
        let t = unary(s, 27, t);
        let m = s.m.cast(c, Cast::FpToUi, t, i32t);
        let most = k(s, 511);
        let m = umin(s, m, most);
        let m = if n == 0 {
            m
        } else {
            let at = k(s, 9 * n as u32);
            s.m.bin(c, Bin::Shl, m, at)
        };
        out = Some(match out {
            Some(o) => s.m.bin(c, Bin::Or, o, m),
            None => m,
        });
    }
    let at = k(s, 27);
    let e = s.m.bin(c, Bin::Shl, e, at);
    s.m.bin(c, Bin::Or, out.expect("three channels"), e)
}

/// The ambient pass's root constants ([`ambient_cs`]).
pub const AMBIENT_DWORDS: u32 = 16;
/// The ambient pass's threads in each direction of a group (8x8).
pub const AMBIENT_GROUP: u32 = 8;
/// Points of the sky image the ambient pass averages in each direction
/// (8x8, at the centres of an 8x8 grid of cells).
pub const AMBIENT_SKY_POINTS: u32 = 8;
/// The most a sky texel counts for in the average: the sun's own texels
/// light by themselves.
pub const AMBIENT_SKY_MOST: f32 = 8.0;
/// The weights of red, green and blue in a light's level (Rec. 709).
pub const AMBIENT_LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// The colour a dark sky's light takes ([`ambient_cs`]).
pub const AMBIENT_NIGHT: [f32; 3] = [0.6, 0.75, 1.0];
/// The sky level from which the light takes the sky's own hue.
pub const AMBIENT_HUE_FROM: f32 = 0.05;
/// The least sky level a power is taken of (no `log2(0)`).
pub const AMBIENT_LEAST_MEAN: f32 = 1e-12;

/// The pass of `victory-gpu`'s `ambient.rs` on an `R32_UINT` image of
/// R9G9B9E5 bits, one thread a texel, in four forms: with `hold`, the
/// reflections the title wrote are held to a part of the light around
/// (belobug 44dcd437, with the floor of c3bd5612), else the image is set
/// to that light; with `sky`, the light around follows the title's sky
/// dome (belobug 705a2d09, e48eb83e, 4f62c2a5), else it is the constant
/// colour of the root constants. The packing is that of `ambient.rs`'s
/// `r9g9b9e5` (rounded to nearest), the unpacking that of D3D. Both views
/// come from the view heap by the slots the constants give.
///
/// ```hlsl
/// cbuffer Pass : register(b0) {
///     uint light_slot, sky_slot, width, height;
///     float3 colour; float held;
///     float gain, least, power, floor_part;
///     uint sky_w, sky_h, pad0, pad1;
/// };
/// static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
/// float3 around() {                       // with `sky`; else `colour`
///     Texture2DArray<float4> sky = ResourceDescriptorHeap[sky_slot];
///     float3 sum = 0.0;
///     for (uint y = 0; y < 8; y++)
///         for (uint x = 0; x < 8; x++)
///             sum += clamp(sky.Load(int4((2 * x + 1) * sky_w / 16, (2 * y + 1) * sky_h / 16, 0, 0)).rgb, 0.0, 8.0);
///     float3 mean = sum * (1.0 / 64.0);
///     float m = dot(mean, LUMA);
///     float3 hue = lerp(float3(0.6, 0.75, 1.0), 0.5 + 0.5 * mean / max(m, 1e-6), saturate(m / 0.05));
///     return hue * (gain * exp2(power * log2(max(m, 1e-12))) + least);
/// }
/// [numthreads(8, 8, 1)]
/// void main(uint3 at : SV_DispatchThreadID) {
///     if (at.x >= width || at.y >= height) return;
///     RWTexture2D<uint> light = ResourceDescriptorHeap[light_slot];
///     float3 a = around();
///     // with `hold`:
///     uint old = light[at.xy];
///     float3 seen = unpack(old);
///     float has = dot(seen, LUMA), most = dot(a, LUMA) * held;
///     float3 low = a * floor_part;
///     light[at.xy] = has > most ? pack(seen * (most / has)) : has < dot(low, LUMA) ? pack(low) : old;
///     // without:
///     light[at.xy] = pack(a);
/// }
/// ```
pub fn ambient_cs(sky: bool, hold: bool) -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([AMBIENT_GROUP, AMBIENT_GROUP, 1]);
    s.user_data = AMBIENT_DWORDS;
    let user = s.user_data_handle();
    let [light_slot, sky_slot, width, height] = constants(&mut s, user, 0);
    let [r, g, bl, held] = constants(&mut s, user, 1);
    let [gain, least, power, floor_part] = constants(&mut s, user, 2);
    let [sky_w, sky_h, _, _] = constants(&mut s, user, 3);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let (ret, f_ret) = (res_ret_i32(&mut s), s.t.res_ret);
    let b = s.entry;
    let (body, exit) = (s.m.new_block(), s.m.new_block());
    let x = s.m.i32(0);
    let at_x = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[x]);
    let y = s.m.i32(1);
    let at_y = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[y]);
    let past_x = s.m.cmp(b, pred::IUGE, at_x, width);
    let past_y = s.m.cmp(b, pred::IUGE, at_y, height);
    let past = s.m.bin(b, Bin::Or, past_x, past_y);
    s.m.terminate(b, Term::CondBr(past, exit, body));

    let c = body;
    let f = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let float = |s: &mut Shader, v: V| s.m.cast(c, Cast::Bitcast, v, f32t);
    let fmax = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]);
    let fmin = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]);
    // Saturate (7), Exp (21, base 2), Log (23, base 2), Round_ni (27, floor).
    let unary = |s: &mut Shader, op: u32, a: V| s.op(c, "unary.f32", Attr::ReadNone, f32t, op, &[a]);
    let luma = |s: &mut Shader, v: [V; 3]| {
        let mut sum = None;
        for (ch, w) in v.into_iter().zip(AMBIENT_LUMA) {
            let w = f(s, w);
            let p = s.m.bin(c, Bin::Mul, ch, w);
            sum = Some(match sum {
                Some(t) => s.m.bin(c, Bin::Add, t, p),
                None => p,
            });
        }
        sum.expect("three channels")
    };
    // R9G9B9E5 bits of a colour, rounded to nearest (`ambient.rs`'s
    // `r9g9b9e5`).
    let pack = |s: &mut Shader, v: [V; 3]| pack_shared(s, c, v);

    // The light around.
    let around: [V; 3] = if sky {
        // Texture2DArray (7), read-only; four components of f32 (0x409).
        let view = s.heap_handle(c, sky_slot, false, false, (7, 0x409));
        let (zero, iu, cells) = (k(&mut s, 0), s.m.undef(i32t), k(&mut s, 2 * AMBIENT_SKY_POINTS));
        let at = |s: &mut Shader, size: V, n: u32| {
            let odd = s.m.i32(2 * n + 1);
            let x = s.m.bin(c, Bin::Mul, odd, size);
            s.m.bin(c, Bin::UDiv, x, cells)
        };
        let xs: Vec<V> = (0..AMBIENT_SKY_POINTS).map(|n| at(&mut s, sky_w, n)).collect();
        let ys: Vec<V> = (0..AMBIENT_SKY_POINTS).map(|n| at(&mut s, sky_h, n)).collect();
        let (none, most) = (f(&mut s, 0.0), f(&mut s, AMBIENT_SKY_MOST));
        let mut sum = [none; 3];
        for &py in &ys {
            for &px in &xs {
                let args = [view, zero, px, py, zero, iu, iu, iu];
                let r = s.op(c, "textureLoad.f32", Attr::ReadOnly, f_ret, 66, &args);
                for (n, total) in sum.iter_mut().enumerate() {
                    let v = s.m.extract(c, r, n as u32);
                    let v = fmax(&mut s, v, none);
                    let v = fmin(&mut s, v, most);
                    *total = s.m.bin(c, Bin::Add, *total, v);
                }
            }
        }
        let share = f(&mut s, 1.0 / (AMBIENT_SKY_POINTS * AMBIENT_SKY_POINTS) as f32);
        let mean = sum.map(|t| s.m.bin(c, Bin::Mul, t, share));
        let m = luma(&mut s, mean);
        // The sky's hue, half washed out, from a dark sky's colour as the
        // sky brightens.
        let tiny = f(&mut s, 1e-6);
        let under = fmax(&mut s, m, tiny);
        let one = f(&mut s, 1.0);
        let inverse = s.m.bin(c, Bin::SDiv, one, under);
        let from = f(&mut s, 1.0 / AMBIENT_HUE_FROM);
        let t = s.m.bin(c, Bin::Mul, m, from);
        let t = unary(&mut s, 7, t);
        let half = f(&mut s, 0.5);
        let power_f = float(&mut s, power);
        let least_mean = f(&mut s, AMBIENT_LEAST_MEAN);
        let base = fmax(&mut s, m, least_mean);
        let log = unary(&mut s, 23, base);
        let log = s.m.bin(c, Bin::Mul, log, power_f);
        let level = unary(&mut s, 21, log);
        let gain_f = float(&mut s, gain);
        let least_f = float(&mut s, least);
        let level = s.m.bin(c, Bin::Mul, level, gain_f);
        let level = s.m.bin(c, Bin::Add, level, least_f);
        let mut around = [none; 3];
        for n in 0..3 {
            let own = s.m.bin(c, Bin::Mul, mean[n], inverse);
            let own = s.m.bin(c, Bin::Mul, own, half);
            let own = s.m.bin(c, Bin::Add, own, half);
            let night = f(&mut s, AMBIENT_NIGHT[n]);
            let d = s.m.bin(c, Bin::Sub, own, night);
            let d = s.m.bin(c, Bin::Mul, d, t);
            let hue = s.m.bin(c, Bin::Add, night, d);
            around[n] = s.m.bin(c, Bin::Mul, hue, level);
        }
        around
    } else {
        [r, g, bl].map(|v| float(&mut s, v))
    };

    // RWTexture2D (2, UAV), one component of u32 (0x105).
    let light = s.heap_handle(c, light_slot, false, false, (2 | 0x1000, 0x105));
    let iu = s.m.undef(i32t);
    let value = if hold {
        let args = [light, iu, at_x, at_y, iu, iu, iu, iu];
        let r = s.op(c, "textureLoad.i32", Attr::ReadOnly, ret, 66, &args);
        let old = s.m.extract(c, r, 0);
        // Unpacked: the 9 bits times 2^(exponent - 24), as (exponent + 103) << 23.
        let e = k(&mut s, 27);
        let e = s.m.bin(c, Bin::LShr, old, e);
        let bias = k(&mut s, 103);
        let e = s.m.bin(c, Bin::Add, e, bias);
        let shift = k(&mut s, 23);
        let e = s.m.bin(c, Bin::Shl, e, shift);
        let scale = s.m.cast(c, Cast::Bitcast, e, f32t);
        let nine = k(&mut s, 511);
        let seen: [V; 3] = std::array::from_fn(|n| {
            let at = s.m.i32(9 * n as u32);
            let m = s.m.bin(c, Bin::LShr, old, at);
            let m = s.m.bin(c, Bin::And, m, nine);
            let m = s.m.cast(c, Cast::UiToFp, m, f32t);
            s.m.bin(c, Bin::Mul, m, scale)
        });
        let has = luma(&mut s, seen);
        let held_f = float(&mut s, held);
        let most = luma(&mut s, around);
        let most = s.m.bin(c, Bin::Mul, most, held_f);
        let part = float(&mut s, floor_part);
        let low = around.map(|v| s.m.bin(c, Bin::Mul, v, part));
        let low_level = luma(&mut s, low);
        let over = s.m.cmp(c, pred::OGT, has, most);
        let under = s.m.cmp(c, pred::OLT, has, low_level);
        // (Picked only where `has` is above `most`, so above 0.)
        let ratio = s.m.bin(c, Bin::SDiv, most, has);
        let scaled = seen.map(|v| s.m.bin(c, Bin::Mul, v, ratio));
        let scaled = pack(&mut s, scaled);
        let low = pack(&mut s, low);
        let raised = s.m.select(c, under, low, old);
        s.m.select(c, over, scaled, raised)
    } else {
        pack(&mut s, around)
    };
    let one = s.m.i8(1);
    let args = [light, at_x, at_y, iu, value, iu, iu, iu, one];
    s.op(c, "textureStore.i32", Attr::NoUnwind, void, 67, &args);
    s.m.terminate(c, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The ray query probe's root constants ([`ray_query_probe_cs`]).
pub const RQ_PROBE_DWORDS: u32 = 16;
/// The ray query probe's root SRV of the top-level structure: `t1` in
/// [`super::ROOT_CBV_SPACE`], root parameter 1 (the form without `heap`).
pub const RQ_PROBE_TLAS: u8 = 1;
/// The ray query probe's root UAV of records: `u2`, root parameter 2.
pub const RQ_PROBE_OUT: u8 = 2;
/// Threads of a group of the ray query probe.
pub const RQ_PROBE_THREADS: u32 = 64;
/// Dwords of a thread's record ([`ray_query_probe_cs`]).
pub const RQ_PROBE_RECORD_DWORDS: u32 = 36;

/// A test of the ray query operations (`ray_query.rs`), not used by any
/// pass: one ray per thread against a top-level structure, its committed
/// hit written to a UAV. Only tests and diagnostics builds have it; the
/// host's other shaders are written as without it.
///
/// Thread `i` (below `count`) traces from `origin + i * step` along
/// `direction` (not normalised) over `[t_min, t_max]`, with the ray flags
/// and instance mask given. Every candidate triangle that is not opaque is
/// committed; after `abort_after` of them (0: never) the walk is aborted.
/// The structure is the root SRV [`RQ_PROBE_TLAS`], or with `heap` the
/// view at the view heap slot `tlas_slot`. Record `i` of [`RQ_PROBE_OUT`]
/// ([`RQ_PROBE_RECORD_DWORDS`] dwords, 144 bytes) holds: the committed
/// status, the instance index, instance id, geometry index, primitive
/// index, t, barycentrics u and v (floats), front face (0 or 1), the
/// candidates committed, the object-to-world and world-to-object
/// transforms (3 rows of 4 floats each, 10-21 and 22-33), the thread's
/// number, and 0. With nothing committed only the status, the count and
/// the number are written; the rest is 0 (the committed accessors are
/// read only after a hit, as `SPV_KHR_ray_query` asks).
///
/// ```hlsl
/// cbuffer Ray : register(b0) {
///     float3 origin; float t_min; float3 direction; float t_max;
///     float3 step; uint count; uint flags, mask, abort_after, tlas_slot;
/// };
/// RaytracingAccelerationStructure tlas;  // or ResourceDescriptorHeap[tlas_slot]
/// RWByteAddressBuffer records;
/// [numthreads(64, 1, 1)]
/// void main(uint3 id : SV_DispatchThreadID) {
///     if (id.x >= count) return;
///     RayDesc ray = { origin + float(id.x) * step, t_min, direction, t_max };
///     RayQuery<RAY_FLAG_NONE> q;
///     q.TraceRayInline(tlas, flags, mask, ray);
///     uint n = 0;
///     while (q.Proceed()) {
///         if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
///             q.CommitNonOpaqueTriangleHit();
///             n++;
///             if (abort_after != 0 && n >= abort_after) q.Abort();
///         }
///     }
///     uint r[36] = (uint[36])0;
///     r[0] = q.CommittedStatus(); r[9] = n; r[34] = id.x;
///     if (r[0] == COMMITTED_TRIANGLE_HIT) {
///         r[1] = q.CommittedInstanceIndex(); r[2] = q.CommittedInstanceID();
///         r[3] = q.CommittedGeometryIndex(); r[4] = q.CommittedPrimitiveIndex();
///         r[5] = asuint(q.CommittedRayT());
///         r[6] = asuint(q.CommittedTriangleBarycentrics().x);
///         r[7] = asuint(q.CommittedTriangleBarycentrics().y);
///         r[8] = q.CommittedTriangleFrontFace() ? 1 : 0;
///         // 10-21: CommittedObjectToWorld3x4(), 22-33: CommittedWorldToObject3x4(), by rows
///     }
///     for (uint k = 0; k < 36; k += 4) records.Store4((id.x * 36 + k) * 4, uint4(r[k], r[k + 1], r[k + 2], r[k + 3]));
/// }
/// ```
#[cfg(any(test, feature = "diagnostics"))]
pub fn ray_query_probe_cs(heap: bool) -> Vec<u8> {
    use super::ray_query::{CANDIDATE_NON_OPAQUE_TRIANGLE, COMMITTED_TRIANGLE_HIT, RTAS_PROPS, State};
    let mut s = Shader::new(false);
    s.threads = Some([RQ_PROBE_THREADS, 1, 1]);
    s.user_data = RQ_PROBE_DWORDS;
    let user = s.user_data_handle();
    let [ox, oy, oz, t_min] = constants(&mut s, user, 0);
    let [dx, dy, dz, t_max] = constants(&mut s, user, 1);
    let [sx, sy, sz, count] = constants(&mut s, user, 2);
    let [ray_flags, mask, abort_after, tlas_slot] = constants(&mut s, user, 3);
    let root_tlas = (!heap).then(|| s.root_rtas_handle(RQ_PROBE_TLAS));
    let out = s.root_uav_handle(RQ_PROBE_OUT);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let b = s.entry;
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let x = k(&mut s, 0);
    let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[x]);
    let blocks: [usize; 9] = std::array::from_fn(|_| s.m.new_block());
    let [pre, head, body, commit, abort, latch, after, hit, exit] = blocks;
    let past = s.m.cmp(b, pred::IUGE, id, count);
    s.m.terminate(b, Term::CondBr(past, exit, pre));

    // The thread's ray, and the walk begun.
    let c = pre;
    let float = |s: &mut Shader, v: V| s.m.cast(c, Cast::Bitcast, v, f32t);
    let n = s.m.cast(c, Cast::UiToFp, id, f32t);
    let mut origin = [ox, oy, oz];
    for (o, step) in origin.iter_mut().zip([sx, sy, sz]) {
        let (base, step) = (float(&mut s, *o), float(&mut s, step));
        let along = s.m.bin(c, Bin::Mul, n, step);
        *o = s.m.bin(c, Bin::Add, base, along);
    }
    let direction = [dx, dy, dz].map(|v| float(&mut s, v));
    let (t_min, t_max) = (float(&mut s, t_min), float(&mut s, t_max));
    let tlas = match root_tlas {
        Some(h) => h,
        None => s.heap_handle(c, tlas_slot, false, false, RTAS_PROPS),
    };
    let q = s.ray_query(c, 0);
    s.trace_ray_inline(c, q, tlas, ray_flags, mask, origin, t_min, direction, t_max);
    s.m.terminate(c, Term::Br(head));

    // The walk: every candidate triangle that is not opaque committed.
    let seen = s.m.phi(head, i32t);
    let more = s.ray_query_proceed(head, q);
    s.m.terminate(head, Term::CondBr(more, body, after));
    let kind = s.ray_query_state(body, q, State::CandidateType);
    let triangle = k(&mut s, CANDIDATE_NON_OPAQUE_TRIANGLE);
    let triangle = s.m.cmp(body, pred::EQ, kind, triangle);
    s.m.terminate(body, Term::CondBr(triangle, commit, latch));
    s.ray_query_commit_triangle(commit, q);
    let one = k(&mut s, 1);
    let counted = s.m.bin(commit, Bin::Add, seen, one);
    let zero = k(&mut s, 0);
    let limited = s.m.cmp(commit, pred::NE, abort_after, zero);
    let reached = s.m.cmp(commit, pred::IUGE, counted, abort_after);
    let stop = s.m.bin(commit, Bin::And, limited, reached);
    s.m.terminate(commit, Term::CondBr(stop, abort, latch));
    s.ray_query_abort(abort, q);
    s.m.terminate(abort, Term::Br(latch));
    let seen_next = s.m.phi(latch, i32t);
    s.m.set_phi(seen_next, vec![(seen, body), (counted, commit), (counted, abort)]);
    s.m.terminate(latch, Term::Br(head));
    s.m.set_phi(seen, vec![(zero, pre), (seen_next, latch)]);

    // The record: status, count and number; the hit's values after a hit.
    let (iu, all, align) = (s.m.undef(i32t), s.m.i8(15), k(&mut s, 4));
    let store = |s: &mut Shader, c: usize, record: &[V; 36]| {
        let size = s.m.i32(4 * RQ_PROBE_RECORD_DWORDS);
        let base = s.m.bin(c, Bin::Mul, id, size);
        for (row, words) in record.chunks(4).enumerate() {
            let offset = s.m.i32(16 * row as u32);
            let at = s.m.bin(c, Bin::Add, base, offset);
            let args = [out, at, iu, words[0], words[1], words[2], words[3], all, align];
            s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
    };
    let status = s.ray_query_state(after, q, State::CommittedStatus);
    let mut record = [zero; 36];
    record[0] = status;
    record[9] = seen;
    record[34] = id;
    let triangle_hit = k(&mut s, COMMITTED_TRIANGLE_HIT);
    let was_hit = s.m.cmp(after, pred::EQ, status, triangle_hit);
    let missed = s.m.new_block();
    s.m.terminate(after, Term::CondBr(was_hit, hit, missed));
    store(&mut s, missed, &record);
    s.m.terminate(missed, Term::Br(exit));

    let c = hit;
    let bits = |s: &mut Shader, v: V| s.m.cast(c, Cast::Bitcast, v, i32t);
    record[1] = s.ray_query_state(c, q, State::CommittedInstanceIndex);
    record[2] = s.ray_query_state(c, q, State::CommittedInstanceId);
    record[3] = s.ray_query_state(c, q, State::CommittedGeometryIndex);
    record[4] = s.ray_query_state(c, q, State::CommittedPrimitiveIndex);
    let t = s.ray_query_state(c, q, State::CommittedRayT);
    record[5] = bits(&mut s, t);
    let [u, v] = s.ray_query_barycentrics(c, q);
    record[6] = bits(&mut s, u);
    record[7] = bits(&mut s, v);
    let front = s.ray_query_state(c, q, State::CommittedFrontFace);
    record[8] = s.m.cast(c, Cast::ZExt, front, i32t);
    for (at, inverse) in [(10, false), (22, true)] {
        let rows = s.ray_query_matrix(c, q, inverse);
        for (n, &e) in rows.iter().flatten().enumerate() {
            record[at + n] = bits(&mut s, e);
        }
    }
    store(&mut s, c, &record);
    s.m.terminate(c, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The bounce estimate's grid of screen regions ([`ambient_gi_gather_cs`]):
/// 16 across and 9 down (the screen's 16:9), one thread each.
pub const GI_CELLS: [u32; 2] = [16, 9];
/// Points of the history image each region averages in each direction
/// (8x8, spread evenly over the region).
pub const GI_POINTS: u32 = 8;
/// The least part of the constant light a region's channel gets: dark
/// corners and a black history keep some light.
pub const GI_FLOOR: f32 = 0.5;
/// The most part of the constant light a region's channel gets: a lamp or a
/// window lights its region at most this much more.
pub const GI_CAP: f32 = 1.5;
/// The largest value a history texel counts for (R11G11B10's largest
/// finite one): infinities count as it, NaN and negatives as 0.
pub const GI_MOST: f32 = 65024.0;
/// Regions whose level (of the roots of their colour) is not above this saw
/// no light at all (a letterbox bar, a black or cleared history): they are
/// left out of the median level, and when no region is above it every
/// region gets the constant light.
pub const GI_LEAST: f32 = 1e-6;
/// The bounce gather's group shared words: each region's level, then the
/// two middle levels of the lit regions (the median's), then one spare
/// word a region for the threads that hold neither.
pub const GI_LDS: u32 = 2 * GI_CELLS[0] * GI_CELLS[1] + 2;
/// The bounce passes' root constants ([`ambient_gi_gather_cs`],
/// [`ambient_gi_apply_cs`]).
pub const GI_DWORDS: u32 = 8;
/// The bounce passes' root UAV of region colours (`u1` in
/// [`super::ROOT_CBV_SPACE`], root parameter 1): per region, row by row,
/// red, green and blue as floats and a fourth word of 0.
pub const GI_REGIONS: u8 = 1;
/// The bytes of a region in [`GI_REGIONS`].
pub const GI_REGION_BYTES: u32 = 16;
/// The apply pass's threads in each direction of a group (8x8).
pub const GI_GROUP: u32 = 8;
/// With `VICTORY_AMBIENT_GI_FOLLOW` ([`ambient_gi_gather_follow_cs`]): the
/// weights of the regions around one (itself in the middle; a region past
/// the screen's edge counts as the edge's), sixteenths: what a region
/// takes for the picture's light near it.
pub const GI_NEAR: [[u32; 3]; 3] = [[1, 2, 1], [2, 4, 2], [1, 2, 1]];
/// The follow gather's group shared words: the plain gather's
/// ([`GI_LDS`]), then each region's mean colour (three words a region).
pub const GI_LDS_FOLLOW: u32 = GI_LDS + 3 * GI_CELLS[0] * GI_CELLS[1];

/// The texel along an axis of `size` texels where point `n` of region
/// `cell` (of `cells` regions on that axis) reads the history: the centres
/// of [`GI_POINTS`] equal parts of the region.
pub fn gi_point(cell: u32, n: u32, size: u32, cells: u32) -> u32 {
    (2 * (GI_POINTS * cell + n) + 1) * size / (2 * GI_POINTS * cells)
}

/// A colour's level, in the order the passes add it up.
fn gi_luma(v: [f32; 3]) -> f32 {
    v[0] * AMBIENT_LUMA[0] + v[1] * AMBIENT_LUMA[1] + v[2] * AMBIENT_LUMA[2]
}

/// The light of each region ([`GI_CELLS`], row by row) as
/// [`ambient_gi_gather_cs`] makes it, on the CPU: `texel(x, y)` is the
/// history image's colour (`width` x `height`), `colour` the constant light
/// of `VICTORY_AMBIENT` (level times tint).
///
/// Each region averages [`GI_POINTS`]^2 texels and takes the square root of
/// each channel; the roots are divided by the median level of the lit
/// regions (above [`GI_LEAST`]; the mean of the two middle ones), so a
/// uniform grey history gives every region `colour` exactly, and the
/// typical region keeps the constant's level whatever a few bright windows,
/// lamps or a sky do (a mean would be pulled up by them and dim the rest of
/// the screen towards the floor); each channel is then held to
/// [`GI_FLOOR`]..[`GI_CAP`] times `colour`. Regions brighter than the median
/// get more light, up to the cap, and darker ones less, down to the floor,
/// so the frame's mean light is not held to the constant's (a third of the
/// screen at the cap and the rest at the median put it a sixth above).
/// The root halves the feedback of the light on itself: the history was
/// lit by the previous frame's light, so a room whose surfaces reflect
/// colour `a` (relative to grey) converges to a light of colour `a` under
/// the tint (one bounce), not `a`^n, and a bright region to its
/// brightness, not past it. No lit region at all
/// ([`GI_LEAST`]): `colour` everywhere.
pub fn gi_regions(texel: impl Fn(u32, u32) -> [f32; 3], width: u32, height: u32, colour: [f32; 3]) -> Vec<[f32; 3]> {
    gi_held(&gi_means(texel, width, height), colour)
}

/// Each region's mean colour of the history image ([`GI_CELLS`], row by
/// row): [`GI_POINTS`]^2 texels a region, negatives and NaN as 0,
/// infinities as [`GI_MOST`].
fn gi_means(texel: impl Fn(u32, u32) -> [f32; 3], width: u32, height: u32) -> Vec<[f32; 3]> {
    let [across, down] = GI_CELLS;
    let share = 1.0 / (GI_POINTS * GI_POINTS) as f32;
    let mut means = Vec::new();
    for cy in 0..down {
        for cx in 0..across {
            let mut sum = [0.0f32; 3];
            for j in 0..GI_POINTS {
                let y = gi_point(cy, j, height, down);
                for i in 0..GI_POINTS {
                    let x = gi_point(cx, i, width, across);
                    let t = texel(x, y);
                    for n in 0..3 {
                        sum[n] += t[n].max(0.0).min(GI_MOST);
                    }
                }
            }
            means.push(sum.map(|s| s * share));
        }
    }
    means
}

/// [`gi_regions`] from the regions' mean colours ([`gi_means`]).
fn gi_held(means: &[[f32; 3]], colour: [f32; 3]) -> Vec<[f32; 3]> {
    let roots: Vec<[f32; 3]> = means.iter().map(|mean| mean.map(f32::sqrt)).collect();
    let mut lit: Vec<f32> =
        roots.iter().map(|&root| gi_luma(root)).filter(|&l| l > GI_LEAST).collect();
    lit.sort_by(f32::total_cmp);
    let Some(&high) = lit.get(lit.len() / 2) else {
        return vec![colour; roots.len()];
    };
    let norm = (lit[(lit.len() - 1) / 2] + high) * 0.5;
    let part = |v: f32| (v / norm).max(GI_FLOOR).min(GI_CAP);
    roots.iter().map(|root| std::array::from_fn(|n| colour[n] * part(root[n]))).collect()
}

/// The light of each region as [`ambient_gi_gather_follow_cs`] makes it
/// (`VICTORY_AMBIENT_GI_FOLLOW`), on the CPU: [`gi_regions`]' light, raised
/// to `gain` times the mean colour of the history image near the region
/// ([`GI_NEAR`]: the region and the eight around it), and that held to
/// `most` times `colour`.
///
/// [`gi_regions`] alone keeps every region within [`GI_FLOOR`]..[`GI_CAP`]
/// of one constant, whatever lights the picture: right in a room the
/// constant was chosen for, and 20 to 60 times too dark in the shade of a
/// sunlit street (the diner's view of the shop front: the sunlit wall at
/// 16, the light in the shade under the canopy 0.6 to 0.9, where the real
/// game's shade is a third to a fifth of the sun). Here the picture gives
/// the level too: what the surfaces around a region sent out in the
/// previous frame, times `gain`, is the light they bounce onto it, so the
/// shade beside a sunlit wall is lit by that wall and a room's wall beside
/// its window by the window, in their colours. Never less than
/// [`gi_regions`]' light: a dark room keeps what it had.
///
/// The light feeds on itself only through surfaces that reflect it: a
/// history lit by this light alone is the surfaces' colour times it, so
/// with `gain` times that colour below 1 it settles (`gain` 0.5 and
/// surfaces reflecting 0.6: a third more than one bounce), and `most`
/// holds it whatever the history holds. The history is taken to be in the
/// light's own units (at the shop front the light 0.88 on a wall
/// reflecting 0.6 gave a colour of 0.2 to 0.5).
pub fn gi_regions_follow(
    texel: impl Fn(u32, u32) -> [f32; 3],
    width: u32,
    height: u32,
    colour: [f32; 3],
    gain: f32,
    most: f32,
) -> Vec<[f32; 3]> {
    let [across, down] = GI_CELLS;
    let means = gi_means(texel, width, height);
    let held = gi_held(&means, colour);
    let mut light = Vec::with_capacity(held.len());
    for cy in 0..down {
        for cx in 0..across {
            let mut near = [0.0f32; 3];
            for (j, row) in GI_NEAR.iter().enumerate() {
                let y = (cy + j as u32).max(1).min(down) - 1;
                for (i, &weight) in row.iter().enumerate() {
                    let x = (cx + i as u32).max(1).min(across) - 1;
                    let mean = means[(y * across + x) as usize];
                    for n in 0..3 {
                        near[n] += weight as f32 * mean[n];
                    }
                }
            }
            let was = held[(cy * across + cx) as usize];
            light.push(std::array::from_fn(|n| {
                let raised = (gain * (near[n] * (1.0 / 16.0))).min(most * colour[n]);
                was[n].max(raised)
            }));
        }
    }
    light
}

/// The light [`ambient_gi_apply_cs`] writes at texel (`x`, `y`) of a
/// `width` x `height` image, on the CPU: bilinear between the centres of
/// the regions around it (`regions` as [`gi_regions`] gives them), held to
/// the outer ones' at the edges.
pub fn gi_texel(regions: &[[f32; 3]], x: u32, y: u32, width: u32, height: u32) -> [f32; 3] {
    let axis = |at: u32, size: u32, cells: u32| {
        let f = (at as f32 + 0.5) * cells as f32 / size as f32 - 0.5;
        let f = f.max(0.0).min((cells - 1) as f32);
        let i = (f.floor() as u32).min(cells - 2);
        (i, f - i as f32)
    };
    let [across, down] = GI_CELLS;
    let ((ix, tx), (iy, ty)) = (axis(x, width, across), axis(y, height, down));
    let at = |cx: u32, cy: u32| regions[(cy * across + cx) as usize];
    let lerp = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] { std::array::from_fn(|n| a[n] + t * (b[n] - a[n])) };
    let top = lerp(at(ix, iy), at(ix + 1, iy), tx);
    let bottom = lerp(at(ix, iy + 1), at(ix + 1, iy + 1), tx);
    lerp(top, bottom, ty)
}

/// The bounce estimate's first pass (`VICTORY_AMBIENT_GI`, `victory-gpu`'s
/// `ambient.rs`): one group of [`GI_CELLS`] threads, one a region, each
/// averaging its part of the history image (the title's lit colour of the
/// previous frame, a float colour texture, from the view heap by the slot
/// the constants give) and writing its light to [`GI_REGIONS`], as
/// [`gi_regions`] computes it.
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint slot, width, height, pad; float3 colour; float pad1; };
/// RWByteAddressBuffer regions : register(u1, space1);
/// groupshared float level[290];
/// static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
/// uint point(uint cell, uint n, uint size, uint cells) { return (2 * (8 * cell + n) + 1) * size / (16 * cells); }
/// [numthreads(16, 9, 1)]
/// void main(uint3 cell : SV_GroupThreadID) {
///     Texture2DArray<float4> history = ResourceDescriptorHeap[slot];
///     float3 sum = 0.0;
///     for (uint j = 0; j < 8; j++)
///         for (uint i = 0; i < 8; i++)
///             sum += min(max(history.Load(int4(point(cell.x, i, width, 16), point(cell.y, j, height, 9), 0, 0)).rgb, 0.0), 65024.0);
///     float3 root = sqrt(sum * (1.0 / 64.0));
///     uint at = cell.y * 16 + cell.x;
///     level[at] = dot(root, LUMA);
///     GroupMemoryBarrierWithGroupSync();
///     // This region's place among the lit ones (ties by place), and how
///     // many are lit; the two middle ones write the median's halves.
///     float mine = level[at];
///     uint rank = 0, lit = 0;
///     for (uint n = 0; n < 144; n++) {
///         float v = level[n];
///         rank += v > 1e-6 && (v < mine || v == mine && n < at) ? 1 : 0;
///         lit += v > 1e-6 ? 1 : 0;
///     }
///     bool counts = mine > 1e-6;
///     level[counts && rank == (lit - 1) / 2 ? 144 : 146 + at] = mine;
///     level[counts && rank == lit / 2 ? 145 : 146 + at] = mine;
///     GroupMemoryBarrierWithGroupSync();
///     float norm = (level[144] + level[145]) * 0.5;
///     float3 light = lit > 0 ? colour * min(max(root / norm, 0.5), 1.5) : colour;
///     regions.Store4(at * 16, uint4(asuint(light), 0));
/// }
/// ```
pub fn ambient_gi_gather_cs() -> Vec<u8> {
    gi_gather(false)
}

/// The bounce estimate's first pass with `VICTORY_AMBIENT_GI_FOLLOW`
/// (`victory-gpu`'s `ambient.rs`): [`ambient_gi_gather_cs`], and each
/// region's light raised to the picture's light near it, as
/// [`gi_regions_follow`] computes it. The constants' two spare words are
/// the gain and the most (times the constant light) it is raised to.
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint slot, width, height; float gain; float3 colour; float most; };
/// groupshared float level[722];
/// // ... as ambient_gi_gather_cs, and before its first barrier:
///     float3 mean = sum * (1.0 / 64.0);
///     level[290 + 3 * at] = mean.r; level[291 + 3 * at] = mean.g; level[292 + 3 * at] = mean.b;
/// // ... and before its store:
///     static const uint NEAR[3][3] = { { 1, 2, 1 }, { 2, 4, 2 }, { 1, 2, 1 } };
///     float3 near = 0.0;
///     for (uint j = 0; j < 3; j++)
///         for (uint i = 0; i < 3; i++) {
///             uint n = 290 + 3 * ((min(max(cell.y + j, 1), 9) - 1) * 16 + min(max(cell.x + i, 1), 16) - 1);
///             near += float(NEAR[j][i]) * float3(level[n], level[n + 1], level[n + 2]);
///         }
///     light = max(light, min(gain * (near * (1.0 / 16.0)), most * colour));
/// ```
pub fn ambient_gi_gather_follow_cs() -> Vec<u8> {
    gi_gather(true)
}

/// [`ambient_gi_gather_cs`], or with `follow` [`ambient_gi_gather_follow_cs`]
/// (without it not one instruction, constant or shared word differs from
/// the pass before the rule: its bytes are tested).
fn gi_gather(follow: bool) -> Vec<u8> {
    let [across, down] = GI_CELLS;
    let mut s = Shader::new(false);
    s.threads = Some([across, down, 1]);
    s.user_data = GI_DWORDS;
    s.lds_dwords = if follow { GI_LDS_FOLLOW } else { GI_LDS };
    let user = s.user_data_handle();
    // (`follow`'s two: the gain, and the most the light is raised to.)
    let [slot, width, height, follow_gain] = constants(&mut s, user, 0);
    let [r, g, bl, follow_most] = constants(&mut s, user, 1);
    let regions = s.root_uav_handle(GI_REGIONS);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let f_ret = s.t.res_ret;
    // One block: every thread meets at the barrier.
    let c = s.entry;
    let f = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let float = |s: &mut Shader, v: V| s.m.cast(c, Cast::Bitcast, v, f32t);
    let word = |s: &mut Shader, v: V| s.m.cast(c, Cast::Bitcast, v, i32t);
    let fmax = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]);
    let fmin = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]);
    let luma = |s: &mut Shader, v: [V; 3]| {
        let mut sum = None;
        for (ch, w) in v.into_iter().zip(AMBIENT_LUMA) {
            let w = f(s, w);
            let p = s.m.bin(c, Bin::Mul, ch, w);
            sum = Some(match sum {
                Some(t) => s.m.bin(c, Bin::Add, t, p),
                None => p,
            });
        }
        sum.expect("three channels")
    };
    let (zero, one) = (k(&mut s, 0), k(&mut s, 1));
    let cx = s.op(c, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
    let cy = s.op(c, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[one]);
    // `gi_point`, for every point of the thread's region on one axis.
    let points = |s: &mut Shader, cell: V, size: V, cells: u32| -> Vec<V> {
        let step = k(s, 2 * GI_POINTS);
        let from = s.m.bin(c, Bin::Mul, cell, step);
        let parts = k(s, 2 * GI_POINTS * cells);
        (0..GI_POINTS)
            .map(|n| {
                let odd = k(s, 2 * n + 1);
                let x = s.m.bin(c, Bin::Add, from, odd);
                let x = s.m.bin(c, Bin::Mul, x, size);
                s.m.bin(c, Bin::UDiv, x, parts)
            })
            .collect()
    };
    let xs = points(&mut s, cx, width, across);
    let ys = points(&mut s, cy, height, down);
    // Texture2DArray (7), read-only; four components of f32 (0x409).
    let history = s.heap_handle(c, slot, false, false, (7, 0x409));
    let iu = s.m.undef(i32t);
    let (none, most) = (f(&mut s, 0.0), f(&mut s, GI_MOST));
    let mut sum = [none; 3];
    for &py in &ys {
        for &px in &xs {
            let args = [history, zero, px, py, zero, iu, iu, iu];
            let t = s.op(c, "textureLoad.f32", Attr::ReadOnly, f_ret, 66, &args);
            for (n, total) in sum.iter_mut().enumerate() {
                let v = s.m.extract(c, t, n as u32);
                let v = fmax(&mut s, v, none);
                let v = fmin(&mut s, v, most);
                *total = s.m.bin(c, Bin::Add, *total, v);
            }
        }
    }
    let share = f(&mut s, 1.0 / (GI_POINTS * GI_POINTS) as f32);
    // Sqrt (24).
    let mut means = [none; 3];
    let root: [V; 3] = std::array::from_fn(|n| {
        means[n] = s.m.bin(c, Bin::Mul, sum[n], share);
        s.op(c, "unary.f32", Attr::ReadNone, f32t, 24, &[means[n]])
    });
    let row = k(&mut s, across);
    let at = s.m.bin(c, Bin::Mul, cy, row);
    let at = s.m.bin(c, Bin::Add, at, cx);
    // Every region's level to group shared memory, then the median of the
    // lit ones (sync and group shared memory: 1 | 8).
    let lds = s.lds();
    let level = luma(&mut s, root);
    let level = word(&mut s, level);
    let ptr = s.m.element(c, lds, at);
    s.m.store(c, ptr, level);
    // With `follow`: the region's mean colour too, for the regions around.
    let three = follow.then(|| k(&mut s, 3));
    if let Some(three) = three {
        let from = s.m.bin(c, Bin::Mul, at, three);
        for (n, mean) in means.into_iter().enumerate() {
            let first = k(&mut s, GI_LDS + n as u32);
            let index = s.m.bin(c, Bin::Add, from, first);
            let ptr = s.m.element(c, lds, index);
            let mean = word(&mut s, mean);
            s.m.store(c, ptr, mean);
        }
    }
    let mode = k(&mut s, 1 | 8);
    s.op(c, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    let mine = s.m.load(c, ptr);
    let mine = float(&mut s, mine);
    let least = f(&mut s, GI_LEAST);
    // This region's place among the lit ones, ties broken by place, so the
    // places are 0..lit; and how many are lit.
    let (mut rank, mut lit) = (zero, zero);
    for n in 0..across * down {
        let index = k(&mut s, n);
        let ptr = s.m.element(c, lds, index);
        let v = s.m.load(c, ptr);
        let v = float(&mut s, v);
        let seen = s.m.cmp(c, pred::OGT, v, least);
        let lower = s.m.cmp(c, pred::OLT, v, mine);
        let same = s.m.cmp(c, pred::OEQ, v, mine);
        let before = s.m.cmp(c, pred::IULT, index, at);
        let tie = s.m.bin(c, Bin::And, same, before);
        let below = s.m.bin(c, Bin::Or, lower, tie);
        let below = s.m.bin(c, Bin::And, below, seen);
        let below = s.m.cast(c, Cast::ZExt, below, i32t);
        rank = s.m.bin(c, Bin::Add, rank, below);
        let seen = s.m.cast(c, Cast::ZExt, seen, i32t);
        lit = s.m.bin(c, Bin::Add, lit, seen);
    }
    // The two middle places write the median's halves to words 144 and
    // 145 (one region both when the count is odd); every other thread to a
    // spare word of its own.
    let counts = s.m.cmp(c, pred::OGT, mine, least);
    let spare = k(&mut s, 2 + across * down);
    let spare = s.m.bin(c, Bin::Add, spare, at);
    let less = s.m.bin(c, Bin::Sub, lit, one);
    let middle = [s.m.bin(c, Bin::LShr, less, one), s.m.bin(c, Bin::LShr, lit, one)];
    let mine_word = word(&mut s, mine);
    for (half, place) in middle.into_iter().enumerate() {
        let here = s.m.cmp(c, pred::EQ, rank, place);
        let here = s.m.bin(c, Bin::And, here, counts);
        let slot = k(&mut s, across * down + half as u32);
        let slot = s.m.select(c, here, slot, spare);
        let ptr = s.m.element(c, lds, slot);
        s.m.store(c, ptr, mine_word);
    }
    s.op(c, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    let halves = [0, 1].map(|half| {
        let index = k(&mut s, across * down + half);
        let ptr = s.m.element(c, lds, index);
        let v = s.m.load(c, ptr);
        float(&mut s, v)
    });
    let both = s.m.bin(c, Bin::Add, halves[0], halves[1]);
    let half = f(&mut s, 0.5);
    let norm = s.m.bin(c, Bin::Mul, both, half);
    let seen = s.m.cmp(c, pred::NE, lit, zero);
    let (low, high) = (f(&mut s, GI_FLOOR), f(&mut s, GI_CAP));
    let colour = [r, g, bl].map(|v| float(&mut s, v));
    // With `follow`: `gi_regions_follow`'s light near the region (the
    // means were stored before the first barrier), times the gain and held
    // to the most.
    let raised: Option<[V; 3]> = three.map(|three| {
        let (gain, most) = (float(&mut s, follow_gain), float(&mut s, follow_most));
        // The regions before, at and after this one on an axis, held to
        // its ends (UMax 39, UMin 40).
        let around = |s: &mut Shader, at: V, cells: u32| -> [V; 3] {
            std::array::from_fn(|d| {
                let step = k(s, d as u32);
                let v = s.m.bin(c, Bin::Add, at, step);
                let first = k(s, 1);
                let v = s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[v, first]);
                let last = k(s, cells);
                let v = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[v, last]);
                s.m.bin(c, Bin::Sub, v, first)
            })
        };
        let (xs, ys) = (around(&mut s, cx, across), around(&mut s, cy, down));
        let mut near = [none; 3];
        for (j, weights) in GI_NEAR.iter().enumerate() {
            for (i, &weight) in weights.iter().enumerate() {
                let region = s.m.bin(c, Bin::Mul, ys[j], row);
                let region = s.m.bin(c, Bin::Add, region, xs[i]);
                let from = s.m.bin(c, Bin::Mul, region, three);
                let weight = f(&mut s, weight as f32);
                for (n, total) in near.iter_mut().enumerate() {
                    let first = k(&mut s, GI_LDS + n as u32);
                    let index = s.m.bin(c, Bin::Add, from, first);
                    let ptr = s.m.element(c, lds, index);
                    let mean = s.m.load(c, ptr);
                    let mean = float(&mut s, mean);
                    let part = s.m.bin(c, Bin::Mul, weight, mean);
                    *total = s.m.bin(c, Bin::Add, *total, part);
                }
            }
        }
        let sixteenth = f(&mut s, 1.0 / 16.0);
        std::array::from_fn(|n| {
            let near = s.m.bin(c, Bin::Mul, near[n], sixteenth);
            let near = s.m.bin(c, Bin::Mul, gain, near);
            let held = s.m.bin(c, Bin::Mul, most, colour[n]);
            fmin(&mut s, near, held)
        })
    });
    let light: [V; 3] = std::array::from_fn(|n| {
        let part = s.m.bin(c, Bin::SDiv, root[n], norm);
        let part = fmax(&mut s, part, low);
        let part = fmin(&mut s, part, high);
        let lit = s.m.bin(c, Bin::Mul, colour[n], part);
        let lit = s.m.select(c, seen, lit, colour[n]);
        let lit = match raised {
            Some(raised) => fmax(&mut s, lit, raised[n]),
            None => lit,
        };
        word(&mut s, lit)
    });
    let four = k(&mut s, GI_REGION_BYTES.trailing_zeros());
    let offset = s.m.bin(c, Bin::Shl, at, four);
    let (all, align) = (s.m.i8(15), k(&mut s, 4));
    let args = [regions, offset, iu, light[0], light[1], light[2], zero, all, align];
    s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(c, Term::Ret);
    s.finish()
}

/// The bounce estimate's second pass: one thread a texel of the indirect
/// light image (an `R32_UINT` image of R9G9B9E5 bits, from the view heap by
/// the slot the constants give), each writing the light of the regions
/// around it ([`GI_REGIONS`], from [`ambient_gi_gather_cs`]) as
/// [`gi_texel`] computes it, packed as [`ambient_cs`] packs.
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint slot, width, height, pad; float4 pad1; };
/// RWByteAddressBuffer regions : register(u1, space1);
/// float3 region(uint x, uint y) { return asfloat(regions.Load3((y * 16 + x) * 16)); }
/// float2 axis(uint at, uint size, uint cells) {
///     float f = min(max((float(at) + 0.5) * float(cells) / float(size) - 0.5, 0.0), float(cells - 1));
///     uint i = min(uint(floor(f)), cells - 2);
///     return float2(i, f - float(i));
/// }
/// [numthreads(8, 8, 1)]
/// void main(uint3 at : SV_DispatchThreadID) {
///     if (at.x >= width || at.y >= height) return;
///     RWTexture2D<uint> light = ResourceDescriptorHeap[slot];
///     float2 u = axis(at.x, width, 16), v = axis(at.y, height, 9);
///     uint x = uint(u.x), y = uint(v.x);
///     float3 top = region(x, y) + u.y * (region(x + 1, y) - region(x, y));
///     float3 bottom = region(x, y + 1) + u.y * (region(x + 1, y + 1) - region(x, y + 1));
///     light[at.xy] = pack(top + v.y * (bottom - top));
/// }
/// ```
pub fn ambient_gi_apply_cs() -> Vec<u8> {
    let [across, down] = GI_CELLS;
    let mut s = Shader::new(false);
    s.threads = Some([GI_GROUP, GI_GROUP, 1]);
    s.user_data = GI_DWORDS;
    let user = s.user_data_handle();
    let [slot, width, height, _] = constants(&mut s, user, 0);
    let regions = s.root_uav_handle(GI_REGIONS);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let (body, exit) = (s.m.new_block(), s.m.new_block());
    let x = s.m.i32(0);
    let at_x = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[x]);
    let y = s.m.i32(1);
    let at_y = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[y]);
    let past_x = s.m.cmp(b, pred::IUGE, at_x, width);
    let past_y = s.m.cmp(b, pred::IUGE, at_y, height);
    let past = s.m.bin(b, Bin::Or, past_x, past_y);
    s.m.terminate(b, Term::CondBr(past, exit, body));

    let c = body;
    let f = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let fmax = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]);
    let fmin = |s: &mut Shader, a: V, b: V| s.op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]);
    // `gi_texel`'s axis: the region before the texel and the part of the
    // way to the next one.
    let axis = |s: &mut Shader, at: V, size: V, cells: u32| {
        let at = s.m.cast(c, Cast::UiToFp, at, f32t);
        let half = f(s, 0.5);
        let t = s.m.bin(c, Bin::Add, at, half);
        let n = f(s, cells as f32);
        let t = s.m.bin(c, Bin::Mul, t, n);
        let size = s.m.cast(c, Cast::UiToFp, size, f32t);
        let t = s.m.bin(c, Bin::SDiv, t, size);
        let t = s.m.bin(c, Bin::Sub, t, half);
        let none = f(s, 0.0);
        let t = fmax(s, t, none);
        let last = f(s, (cells - 1) as f32);
        let t = fmin(s, t, last);
        // Round_ni (27, floor).
        let floor = s.op(c, "unary.f32", Attr::ReadNone, f32t, 27, &[t]);
        let i = s.m.cast(c, Cast::FpToUi, floor, i32t);
        let before = k(s, cells - 2);
        let i = s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[i, before]);
        let back = s.m.cast(c, Cast::UiToFp, i, f32t);
        (i, s.m.bin(c, Bin::Sub, t, back))
    };
    let (ix, tx) = axis(&mut s, at_x, width, across);
    let (iy, ty) = axis(&mut s, at_y, height, down);
    let iu = s.m.undef(i32t);
    let (all, align) = (s.m.i8(15), k(&mut s, 4));
    let region = |s: &mut Shader, dx: u32, dy: u32| -> [V; 3] {
        let row = k(s, across);
        let (dx, dy) = (k(s, dx), k(s, dy));
        let y = s.m.bin(c, Bin::Add, iy, dy);
        let x = s.m.bin(c, Bin::Add, ix, dx);
        let at = s.m.bin(c, Bin::Mul, y, row);
        let at = s.m.bin(c, Bin::Add, at, x);
        let shift = k(s, GI_REGION_BYTES.trailing_zeros());
        let offset = s.m.bin(c, Bin::Shl, at, shift);
        let loaded = s.op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[regions, offset, iu, all, align]);
        std::array::from_fn(|n| {
            let v = s.m.extract(c, loaded, n as u32);
            s.m.cast(c, Cast::Bitcast, v, f32t)
        })
    };
    let lerp = |s: &mut Shader, a: [V; 3], b: [V; 3], t: V| -> [V; 3] {
        std::array::from_fn(|n| {
            let d = s.m.bin(c, Bin::Sub, b[n], a[n]);
            let d = s.m.bin(c, Bin::Mul, t, d);
            s.m.bin(c, Bin::Add, a[n], d)
        })
    };
    let (a, b2) = (region(&mut s, 0, 0), region(&mut s, 1, 0));
    let top = lerp(&mut s, a, b2, tx);
    let (c0, d) = (region(&mut s, 0, 1), region(&mut s, 1, 1));
    let bottom = lerp(&mut s, c0, d, tx);
    let value = lerp(&mut s, top, bottom, ty);
    let value = pack_shared(&mut s, c, value);
    // RWTexture2D (2, UAV), one component of u32 (0x105).
    let light = s.heap_handle(c, slot, false, false, (2 | 0x1000, 0x105));
    let one = s.m.i8(1);
    let args = [light, at_x, at_y, iu, value, iu, iu, iu, one];
    s.op(c, "textureStore.i32", Attr::NoUnwind, void, 67, &args);
    s.m.terminate(c, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The sampler pass's shader (tools/driver-cold-starts-2026-11-27.md, 2B):
/// one sample through the static sampler `s0`, stored, so that the host's
/// compiler cannot drop the sampler. It is made, never run: the pipeline
/// only has the driver meet the sampler. `comparison` declares `s0` a
/// comparison sampler and samples with a reference, as a comparison
/// sampler must be used.
///
/// ```hlsl
/// SamplerState s : register(s0); // SamplerComparisonState with `comparison`
/// [numthreads(1, 1, 1)]
/// void main() {
///     Texture2D<float4> t = ResourceDescriptorHeap[0];
///     RWTexture2D<float> u = ResourceDescriptorHeap[1];
///     u[uint2(0, 0)] = t.SampleLevel(s, float2(0.5, 0.5), 0).x;
///     // with `comparison`: t.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.5)
/// }
/// ```
pub fn sampler_place_cs(comparison: bool) -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    s.samplers = 1;
    s.cmp_samplers = u64::from(comparison);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let ret = s.t.res_ret;
    let b = s.entry;
    let (zero, one) = (s.m.i32(0), s.m.i32(1));
    // Texture2D (2), four components of f32 (0x409).
    let texture = s.heap_handle(b, zero, false, false, (2, 0x409));
    let sampler = s.sampler_handle(b, 0);
    let (fu, iu) = (s.m.undef(f32t), s.m.undef(i32t));
    let (half, level) = (s.m.f32(0.5f32.to_bits()), s.m.f32(0));
    let mut args = vec![texture, sampler, half, half, fu, fu, zero, zero, iu];
    let sampled = if comparison {
        args.push(half);
        s.op(b, "sampleCmpLevelZero.f32", Attr::ReadOnly, ret, 65, &args)
    } else {
        args.push(level);
        s.op(b, "sampleLevel.f32", Attr::ReadOnly, ret, 62, &args)
    };
    let x = s.m.extract(b, sampled, 0);
    // RWTexture2D (2, UAV), one component of f32 (0x109).
    let image = s.heap_handle(b, one, false, false, (2 | 0x1000, 0x109));
    let mask = s.m.i8(1);
    let args = [image, zero, zero, iu, x, fu, fu, fu, mask];
    s.op(b, "textureStore.f32", Attr::NoUnwind, void, 67, &args);
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// The irradiance cache census's root constants ([`cache_census_cs`]).
pub const CENSUS_DWORDS: u32 = 4;
/// Its threads a group (one grid entry each).
pub const CENSUS_GROUP: u32 = 64;
/// Its root views of the grid (`t1` or `u1` in [`super::ROOT_CBV_SPACE`],
/// root parameter 1) and of the counters (`u2`, parameter 2).
pub const CENSUS_GRID: u8 = 1;
pub const CENSUS_COUNTS: u8 = 2;
/// Bit 29 of a grid entry: its probe is inside geometry, and no reader
/// takes it. A word of -1 (no entry) has it set.
pub const CENSUS_INSIDE: u32 = 1 << 29;
/// The bits of a grid entry that give its probe a room: the room (17-28)
/// and exterior (31).
pub const CENSUS_ROOMED: u32 = 0x9ffe_0000;
/// Words of the counters buffer ([`CENSUS_COUNTS`], [`FLOOR_COUNTS`]): the
/// grid entries whose probe has no room (neither inside geometry nor
/// exterior: those `crate::rooms` opens), those whose probe has a room or
/// is exterior (not inside geometry), the light mixer's records read, the
/// adaptive ones among them, and those of them at the floor.
pub const ROOM_COUNTS: [&str; 5] = ["no room", "a room", "records", "adaptive", "at the floor"];

/// The census's word for grid entry `e` ([`ROOM_COUNTS`]): 0 for a probe
/// with no room, 1 for one with a room or exterior; `None` for no entry or
/// a probe inside geometry (not counted).
pub fn census_class(e: u32) -> Option<usize> {
    if e & CENSUS_INSIDE != 0 {
        None
    } else if e & CENSUS_ROOMED == 0 {
        Some(0)
    } else {
        Some(1)
    }
}

/// The irradiance cache census (`victory-gpu`'s `cache_rooms.rs`), after
/// each pass of the cache's spatial filter: one thread a grid entry,
/// counting the entries of each [`census_class`] into the counters' words 0
/// and 1. It writes nothing of the title's. With `grid_uav` the grid is a
/// root UAV, else a root SRV (the host's copy may be either).
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint entries; uint3 pad; };
/// ByteAddressBuffer grid : register(t1, space1);   // or RW..., u1, with `grid_uav`
/// RWByteAddressBuffer counts : register(u2, space1);
/// [numthreads(64, 1, 1)]
/// void main(uint id : SV_DispatchThreadID) {
///     uint e = grid.Load(min(id, entries - 1) * 4);
///     bool counted = id < entries && (e & 0x20000000) == 0;
///     bool roomed = (e & 0x9ffe0000) != 0;
///     uint none = WaveActiveSum(counted && !roomed ? 1 : 0);
///     uint some = WaveActiveSum(counted && roomed ? 1 : 0);
///     if (WaveIsFirstLane() && none + some != 0) { counts.InterlockedAdd(0, none); counts.InterlockedAdd(4, some); }
/// }
/// ```
pub fn cache_census_cs(grid_uav: bool) -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([CENSUS_GROUP, 1, 1]);
    s.user_data = CENSUS_DWORDS;
    s.flags |= super::shader::flags::WAVE_OPS;
    let user = s.user_data_handle();
    let [entries, _, _, _] = constants(&mut s, user, 0);
    let grid = if grid_uav { s.root_uav_handle(CENSUS_GRID) } else { s.root_srv_handle(CENSUS_GRID) };
    let counts = s.root_uav_handle(CENSUS_COUNTS);
    let (i32t, i1) = (s.t.i32, s.t.i1);
    let ret = res_ret_i32(&mut s);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (iu, one_word, align) = (s.m.undef(i32t), s.m.i8(1), k(&mut s, 4));
    let (zero, one, two) = (k(&mut s, 0), k(&mut s, 1), k(&mut s, 2));
    let (sum_op, unsigned) = (s.m.i8(0), s.m.i8(1));
    let b = s.entry;
    let (add, exit) = (s.m.new_block(), s.m.new_block());
    let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    // The entry (a clamped index: root views have no bounds).
    let inside = s.m.cmp(b, pred::IULT, id, entries);
    let last = s.m.bin(b, Bin::Sub, entries, one);
    let at = s.m.select(b, inside, id, last);
    let at = s.m.bin(b, Bin::Shl, at, two);
    let e = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[grid, at, iu, one_word, align]);
    let e = s.m.extract(b, e, 0);
    let inside_bit = k(&mut s, CENSUS_INSIDE);
    let in_geometry = s.m.bin(b, Bin::And, e, inside_bit);
    let out_of_geometry = s.m.cmp(b, pred::EQ, in_geometry, zero);
    let counted = s.m.bin(b, Bin::And, inside, out_of_geometry);
    let roomed_bits = k(&mut s, CENSUS_ROOMED);
    let room_bits = s.m.bin(b, Bin::And, e, roomed_bits);
    let roomed = s.m.cmp(b, pred::NE, room_bits, zero);
    let no_room = s.m.cmp(b, pred::EQ, room_bits, zero);
    let none = s.m.bin(b, Bin::And, counted, no_room);
    let some = s.m.bin(b, Bin::And, counted, roomed);
    let sums: Vec<V> = [none, some]
        .into_iter()
        .map(|cond| {
            let n = s.m.select(b, cond, one, zero);
            s.op(b, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[n, sum_op, unsigned])
        })
        .collect();
    let lead = s.op(b, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
    let total = s.m.bin(b, Bin::Add, sums[0], sums[1]);
    let any = s.m.cmp(b, pred::NE, total, zero);
    let lead_any = s.m.bin(b, Bin::And, lead, any);
    s.m.terminate(b, Term::CondBr(lead_any, add, exit));
    let add_op = k(&mut s, 0);
    for (word, sum) in (0u32..).zip(sums) {
        let byte = k(&mut s, 4 * word);
        s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[counts, add_op, byte, iu, iu, sum]);
    }
    s.m.terminate(add, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The light mixer's floor count's root constants ([`mixer_floor_cs`]).
pub const FLOOR_DWORDS: u32 = 8;
/// Its threads a group, one record each (the host dispatches enough groups
/// for the records its views hold, [`floor_groups`]).
pub const FLOOR_THREADS: u32 = 64;
/// The most groups of a floor count (4,096 records; ph6's arrays held 8
/// and 21).
pub const FLOOR_GROUPS: u32 = 64;
/// Its root views: the record count (`t1`/`u1`), the records (`t2`/`u2`),
/// the outputs (`t3`/`u3`) and the counters (`u4`), parameters 1 to 4.
pub const FLOOR_COUNT: u8 = 1;
pub const FLOOR_RECORDS: u8 = 2;
pub const FLOOR_OUTPUTS: u8 = 3;
pub const FLOOR_COUNTS: u8 = 4;
/// A light mixer record's bytes, and where its flags, base intensity and
/// output's intensity are (ab619d0b7b7684d2: thread i reads record i of
/// 128 bytes and stores float4 i; flags at dword 16, base at dword 11,
/// the intensity in the output's w).
pub const MIXER_RECORD: u32 = 128;
pub const MIXER_FLAGS: u32 = 64;
pub const MIXER_BASE: u32 = 44;
pub const MIXER_OUTPUT: u32 = 16;
pub const MIXER_INTENSITY: u32 = 12;
/// The flag of a record on the ambient-adaptive intensity path (0x1cc).
pub const MIXER_ADAPTIVE: u32 = 0x100;
/// How far over the floor an intensity still counts as at it (the
/// product's rounding).
pub const MIXER_FLOOR_SLACK: f32 = 1.001;

/// The groups of a floor count over `record_bytes` of records and
/// `output_bytes` of their outputs: one thread for each record both hold,
/// at least one group, at most [`FLOOR_GROUPS`].
pub fn floor_groups(record_bytes: u64, output_bytes: u64) -> u32 {
    let records = (record_bytes / u64::from(MIXER_RECORD)).min(output_bytes / u64::from(MIXER_OUTPUT));
    records.div_ceil(u64::from(FLOOR_THREADS)).clamp(1, u64::from(FLOOR_GROUPS)) as u32
}

/// Whether a light mixer record of `flags` and base intensity `base`
/// whose output's intensity is `w` is an adaptive one at the floor
/// `floor` (the curve's least factor, its constant buffer's word 2).
pub fn at_floor(flags: u32, base: f32, w: f32, floor: f32) -> bool {
    flags & MIXER_ADAPTIVE != 0 && base > 0.0 && w <= base * floor * MIXER_FLOOR_SLACK
}

/// The light mixer's floor count (`victory-gpu`'s `cache_rooms.rs`), after
/// a `LightMixOutputCS_Scene_Lights` dispatch: one thread a record of one
/// of its record arrays ([`floor_groups`] groups), counting the records read, the adaptive
/// ones and those at the floor ([`at_floor`]) into the counters' words 2,
/// 3 and 4. Form bits 0-2: the count, records and outputs are root UAVs
/// (else root SRVs).
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint count_word, record_bytes, output_bytes, count_bytes; float floor; uint3 pad; };
/// [numthreads(64, 1, 1)]
/// void main(uint i : SV_DispatchThreadID) {
///     uint n = count_word * 4 + 4 <= count_bytes ? count.Load(count_word * 4) : 0;
///     bool read = i < n && (i + 1) * 128 <= record_bytes && (i + 1) * 16 <= output_bytes;
///     uint r = read ? i : 0;
///     uint flags = records.Load(r * 128 + 64);
///     float base = asfloat(records.Load(r * 128 + 44)), w = asfloat(outputs.Load(r * 16 + 12));
///     bool adaptive = read && (flags & 0x100) != 0;
///     bool low = adaptive && base > 0.0 && w <= base * floor * 1.001;
///     // wave sums of read, adaptive and low, added by the first lane to words 2, 3, 4
/// }
/// ```
pub fn mixer_floor_cs(form: u8) -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([FLOOR_THREADS, 1, 1]);
    s.user_data = FLOOR_DWORDS;
    s.flags |= super::shader::flags::WAVE_OPS;
    let user = s.user_data_handle();
    let [count_word, record_bytes, output_bytes, count_bytes] = constants(&mut s, user, 0);
    let [floor_k, _, _, _] = constants(&mut s, user, 1);
    let view = |s: &mut Shader, slot: u8, bit: u8| {
        if form >> bit & 1 != 0 { s.root_uav_handle(slot) } else { s.root_srv_handle(slot) }
    };
    let count = view(&mut s, FLOOR_COUNT, 0);
    let records = view(&mut s, FLOOR_RECORDS, 1);
    let outputs = view(&mut s, FLOOR_OUTPUTS, 2);
    let counts = s.root_uav_handle(FLOOR_COUNTS);
    let (i32t, f32t, i1) = (s.t.i32, s.t.f32, s.t.i1);
    let ret = res_ret_i32(&mut s);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (iu, one_word, align) = (s.m.undef(i32t), s.m.i8(1), k(&mut s, 4));
    let (zero, one, four) = (k(&mut s, 0), k(&mut s, 1), k(&mut s, 4));
    let (sum_op, unsigned) = (s.m.i8(0), s.m.i8(1));
    let b = s.entry;
    let load = |s: &mut Shader, h: V, at: V| {
        let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, at, iu, one_word, align]);
        s.m.extract(b, r, 0)
    };
    let i = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let at = s.m.bin(b, Bin::Mul, count_word, four);
    let end = s.m.bin(b, Bin::Add, at, four);
    let has = s.m.cmp(b, pred::IULE, end, count_bytes);
    let at = s.m.select(b, has, at, zero);
    let n = load(&mut s, count, at);
    let n = s.m.select(b, has, n, zero);
    let next = s.m.bin(b, Bin::Add, i, one);
    let size = k(&mut s, MIXER_RECORD);
    let need = s.m.bin(b, Bin::Mul, next, size);
    let fits = s.m.cmp(b, pred::IULE, need, record_bytes);
    let out_size = k(&mut s, MIXER_OUTPUT);
    let need_out = s.m.bin(b, Bin::Mul, next, out_size);
    let fits_out = s.m.cmp(b, pred::IULE, need_out, output_bytes);
    let read = s.m.cmp(b, pred::IULT, i, n);
    let read = s.m.bin(b, Bin::And, read, fits);
    let read = s.m.bin(b, Bin::And, read, fits_out);
    let r = s.m.select(b, read, i, zero);
    let rec = s.m.bin(b, Bin::Mul, r, size);
    let flags_at = k(&mut s, MIXER_FLAGS);
    let flags_at = s.m.bin(b, Bin::Add, rec, flags_at);
    let flags = load(&mut s, records, flags_at);
    let base_at = k(&mut s, MIXER_BASE);
    let base_at = s.m.bin(b, Bin::Add, rec, base_at);
    let base = load(&mut s, records, base_at);
    let base = s.m.cast(b, Cast::Bitcast, base, f32t);
    let out = s.m.bin(b, Bin::Mul, r, out_size);
    let w_at = k(&mut s, MIXER_INTENSITY);
    let w_at = s.m.bin(b, Bin::Add, out, w_at);
    let w = load(&mut s, outputs, w_at);
    let w = s.m.cast(b, Cast::Bitcast, w, f32t);
    let adaptive_bit = k(&mut s, MIXER_ADAPTIVE);
    let adaptive = s.m.bin(b, Bin::And, flags, adaptive_bit);
    let adaptive = s.m.cmp(b, pred::NE, adaptive, zero);
    let adaptive = s.m.bin(b, Bin::And, adaptive, read);
    let none = s.m.f32(0f32.to_bits());
    let lit = s.m.cmp(b, pred::OGT, base, none);
    let floor_f = s.m.cast(b, Cast::Bitcast, floor_k, f32t);
    let slack = s.m.f32(MIXER_FLOOR_SLACK.to_bits());
    let low = s.m.bin(b, Bin::Mul, base, floor_f);
    let low = s.m.bin(b, Bin::Mul, low, slack);
    let under = s.m.cmp(b, pred::OLE, w, low);
    let at_floor = s.m.bin(b, Bin::And, adaptive, lit);
    let at_floor = s.m.bin(b, Bin::And, at_floor, under);
    let sums: Vec<V> = [read, adaptive, at_floor]
        .into_iter()
        .map(|cond| {
            let n = s.m.select(b, cond, one, zero);
            s.op(b, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[n, sum_op, unsigned])
        })
        .collect();
    let lead = s.op(b, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
    let (add, exit) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(b, Term::CondBr(lead, add, exit));
    let add_op = k(&mut s, 0);
    for (word, sum) in (2u32..).zip(sums) {
        let byte = k(&mut s, 4 * word);
        s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[counts, add_op, byte, iu, iu, sum]);
    }
    s.m.terminate(add, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s.finish()
}

/// The volume cap's root constants ([`volume_cap_cs`]).
pub const VOLUME_CAP_DWORDS: u32 = 8;
/// Its threads in each direction of a group (4x4x4, one a texel).
pub const VOLUME_CAP_GROUP: u32 = 4;
/// Its root UAV of counters (`u1` in [`super::ROOT_CBV_SPACE`], root
/// parameter 1).
pub const VOLUME_CAP_COUNTS: u8 = 1;
/// The counters a volume has, from the word its constants give: the
/// texels held to the cap, those of them that were far over it (more than
/// [`VOLUME_CAP_FAR`] times), and the texels with a NaN (left as they
/// were).
pub const VOLUME_CAP_COUNTED: [&str; 3] = ["held", "far over", "not a number"];
/// From how many times the cap a held texel counts as far over it: light
/// of another order than the cap's (a missed ray's sky in a room), where a
/// lamp's shaft trimmed is not.
pub const VOLUME_CAP_FAR: f32 = 8.0;
/// The largest value a channel of R11G11B10 holds that is a number
/// ((1 + 63/64) x 2^15, the 11-bit channels'): what an infinity counts as.
pub const VOLUME_CAP_MOST: f32 = 65024.0;

/// What the volume cap does with one texel ([`volume_capped`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Capped {
    /// At or under the cap: not written.
    Kept,
    /// A channel is a NaN: not written, counted apart (no level can be
    /// taken of it, and the cap does not decide what it should be).
    NotANumber,
    /// Over the cap: written as `to`, the same hue at the cap's level;
    /// `far` if it was more than [`VOLUME_CAP_FAR`] times the cap.
    Held { to: [f32; 3], far: bool },
}

/// The cap of [`volume_cap_cs`] on one texel `c` of a volume of light, as
/// the pass computes it: `cap` is the most its level
/// ([`AMBIENT_LUMA`]) may be. A NaN and an infinity are told by their bits
/// (a driver's fast math may fold a float compare's NaN case); an infinite
/// channel counts as [`VOLUME_CAP_MOST`], so the product by the ratio is a
/// number.
pub fn volume_capped(c: [f32; 3], cap: f32) -> Capped {
    const TOP: u32 = 0x7f80_0000;
    let bits = c.map(f32::to_bits);
    if bits.iter().any(|b| b & TOP == TOP && b & 0x007f_ffff != 0) {
        return Capped::NotANumber;
    }
    let c: [f32; 3] = std::array::from_fn(|n| if bits[n] & TOP == TOP { VOLUME_CAP_MOST } else { c[n] });
    let has = c[0] * AMBIENT_LUMA[0] + c[1] * AMBIENT_LUMA[1] + c[2] * AMBIENT_LUMA[2];
    if has > cap {
        let ratio = cap / has;
        Capped::Held { to: c.map(|v| v * ratio), far: has > cap * VOLUME_CAP_FAR }
    } else {
        Capped::Kept
    }
}

/// The volume cap (`victory-gpu`'s `air_cap.rs`), after the last program
/// of the title's that writes a volume of light (R11G11B10 floats in a 3D
/// texture, from the view heap by the slot the constants give): one thread
/// a texel, each holding its texel's level to `cap` ([`volume_capped`]) and
/// writing it only where it was over. The texels held, those far over and
/// those with a NaN are counted into the counters' words `word` to
/// `word + 2` ([`VOLUME_CAP_COUNTED`]). The
/// mechanism is foxhound's `clear_air` (crates/victory-gpu/src/ambient.rs,
/// 4000506), written afresh: its cap follows an estimate of the room's
/// light this tree does not have, ours is a constant of the host's.
///
/// ```hlsl
/// cbuffer Pass : register(b0) { uint slot, width, height, depth; float cap; uint word; uint2 pad; };
/// RWByteAddressBuffer counts : register(u1, space1);
/// static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
/// [numthreads(4, 4, 4)]
/// void main(uint3 at : SV_DispatchThreadID) {
///     RWTexture3D<float4> volume = ResourceDescriptorHeap[slot];
///     uint3 size = uint3(width, height, depth);
///     bool inside = all(at < size);
///     uint3 p = inside ? at : size - 1;                 // per axis
///     float3 c = volume[p].rgb;
///     uint3 bits = asuint(c);
///     bool3 top = (bits & 0x7f800000) == 0x7f800000;    // an infinity or a NaN
///     bool nan = inside && any(top && (bits & 0x007fffff) != 0);
///     c = top ? 65024.0 : c;
///     float has = dot(c, LUMA);
///     bool over = inside && !nan && has > cap;
///     bool far = over && has > cap * 8.0;
///     uint held = WaveActiveSum(over ? 1 : 0), fars = WaveActiveSum(far ? 1 : 0), nans = WaveActiveSum(nan ? 1 : 0);
///     bool lead = WaveIsFirstLane();
///     if (over) volume[p] = float4(c * (cap / has), 0.0);
///     if (lead && held + nans != 0) {
///         counts.InterlockedAdd(word * 4, held);
///         counts.InterlockedAdd(word * 4 + 4, fars);
///         counts.InterlockedAdd(word * 4 + 8, nans);
///     }
/// }
/// ```
pub fn volume_cap_cs() -> Vec<u8> {
    volume_cap_shader().finish()
}

/// [`volume_cap_cs`] before it is written out: its blocks are the entry
/// (everything but the writes), the store, where both meet again, the
/// counters' adds and the end.
fn volume_cap_shader() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([VOLUME_CAP_GROUP; 3]);
    s.user_data = VOLUME_CAP_DWORDS;
    s.flags |= super::shader::flags::WAVE_OPS | super::shader::flags::TYPED_UAV_LOADS;
    let user = s.user_data_handle();
    let [slot, width, height, depth] = constants(&mut s, user, 0);
    let [cap, word, _, _] = constants(&mut s, user, 1);
    let counts = s.root_uav_handle(VOLUME_CAP_COUNTS);
    let (i32t, f32t, i1, void) = (s.t.i32, s.t.f32, s.t.i1, s.t.void);
    let ret = s.t.res_ret;
    let b = s.entry;
    let (store, next, add, exit) = (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (zero, one, iu) = (k(&mut s, 0), k(&mut s, 1), s.m.undef(i32t));
    // The texel, and whether the thread has one (a place inside the
    // volume is read either way: the wave operations below want every
    // thread there).
    let mut inside = None;
    let mut at = [zero; 3];
    for (n, size) in [width, height, depth].into_iter().enumerate() {
        let axis = k(&mut s, n as u32);
        let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[axis]);
        let within = s.m.cmp(b, pred::IULT, id, size);
        let last = s.m.bin(b, Bin::Sub, size, one);
        at[n] = s.m.select(b, within, id, last);
        inside = Some(match inside {
            Some(all) => s.m.bin(b, Bin::And, all, within),
            None => within,
        });
    }
    let inside = inside.expect("three axes");
    // RWTexture3D (4, UAV), four components of f32 (0x409), as a
    // translated program declares a volume it loads from.
    let volume = s.heap_handle(b, slot, false, false, (4 | 0x1000, 0x409));
    let args = [volume, iu, at[0], at[1], at[2], iu, iu, iu];
    let texel = s.op(b, "textureLoad.f32", Attr::ReadOnly, ret, 66, &args);
    let (top_bits, low_bits) = (k(&mut s, 0x7f80_0000), k(&mut s, 0x007f_ffff));
    let most = s.m.f32(VOLUME_CAP_MOST.to_bits());
    let mut nan = None;
    let mut has = None;
    let mut c = [most; 3];
    for (n, weight) in AMBIENT_LUMA.into_iter().enumerate() {
        let v = s.m.extract(b, texel, n as u32);
        let bits = s.m.cast(b, Cast::Bitcast, v, i32t);
        let e = s.m.bin(b, Bin::And, bits, top_bits);
        let top = s.m.cmp(b, pred::EQ, e, top_bits);
        let low = s.m.bin(b, Bin::And, bits, low_bits);
        let some = s.m.cmp(b, pred::NE, low, zero);
        let bad = s.m.bin(b, Bin::And, top, some);
        nan = Some(match nan {
            Some(any) => s.m.bin(b, Bin::Or, any, bad),
            None => bad,
        });
        c[n] = s.m.select(b, top, most, v);
        let weight = s.m.f32(weight.to_bits());
        let part = s.m.bin(b, Bin::Mul, c[n], weight);
        has = Some(match has {
            Some(sum) => s.m.bin(b, Bin::Add, sum, part),
            None => part,
        });
    }
    let (nan, has) = (nan.expect("three channels"), has.expect("three channels"));
    let nan = s.m.bin(b, Bin::And, nan, inside);
    let yes = s.m.bool(true);
    let number = s.m.bin(b, Bin::Xor, nan, yes);
    let cap = s.m.cast(b, Cast::Bitcast, cap, f32t);
    let over = s.m.cmp(b, pred::OGT, has, cap);
    let over = s.m.bin(b, Bin::And, over, inside);
    let over = s.m.bin(b, Bin::And, over, number);
    let times = s.m.f32(VOLUME_CAP_FAR.to_bits());
    let far_from = s.m.bin(b, Bin::Mul, cap, times);
    let far = s.m.cmp(b, pred::OGT, has, far_from);
    let far = s.m.bin(b, Bin::And, far, over);
    let (sum_op, unsigned) = (s.m.i8(0), s.m.i8(1));
    let sums: Vec<V> = [over, far, nan]
        .into_iter()
        .map(|cond| {
            let n = s.m.select(b, cond, one, zero);
            s.op(b, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[n, sum_op, unsigned])
        })
        .collect();
    let lead = s.op(b, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
    // (A texel far over is a texel held: the two sums say whether any is
    // to add.)
    let total = s.m.bin(b, Bin::Add, sums[0], sums[2]);
    let any = s.m.cmp(b, pred::NE, total, zero);
    let lead_any = s.m.bin(b, Bin::And, lead, any);
    s.m.terminate(b, Term::CondBr(over, store, next));

    // (Only where `has` is above `cap`, so above 0. A translated program's
    // stores give all four channels too; the format keeps three.)
    let ratio = s.m.bin(store, Bin::SDiv, cap, has);
    let held = c.map(|v| s.m.bin(store, Bin::Mul, v, ratio));
    let (none, all) = (s.m.f32(0), s.m.i8(0xF));
    let args = [volume, at[0], at[1], at[2], held[0], held[1], held[2], none, all];
    s.op(store, "textureStore.f32", Attr::NoUnwind, void, 67, &args);
    s.m.terminate(store, Term::Br(next));

    s.m.terminate(next, Term::CondBr(lead_any, add, exit));
    let (add_op, two) = (k(&mut s, 0), k(&mut s, 2));
    let first = s.m.bin(add, Bin::Shl, word, two);
    for (n, sum) in (0u32..).zip(sums) {
        let step = k(&mut s, 4 * n);
        let byte = s.m.bin(add, Bin::Add, first, step);
        s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[counts, add_op, byte, iu, iu, sum]);
    }
    s.m.terminate(add, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s
}

/// The host structures' card indices pass's root constants
/// ([`rt_indices_cs`]).
pub const RT_INDICES_DWORDS: u32 = 8;
/// Its threads in a group (one a triangle).
pub const RT_INDICES_GROUP: u32 = 64;
/// Its root SRV of the card's copy of the title's indices (`t1` in
/// [`super::ROOT_CBV_SPACE`], root parameter 1), its root UAV the checked
/// indices go to (`u2`, parameter 2) and its root UAV of counters (`u3`,
/// parameter 3).
pub const RT_INDICES_FROM: u8 = 1;
pub const RT_INDICES_OUT: u8 = 2;
pub const RT_INDICES_COUNTS: u8 = 3;

/// What [`rt_indices_cs`] makes of a geometry's indices: `from` the bytes
/// its root SRV reads (from a 4-byte boundary), the first index `skew`
/// bytes in, `triangles` triangles of 16-bit indices (or 32-bit, `wide`,
/// `skew` 0): three 32-bit indices a triangle, and the triangles with an
/// index at or past `vertices` written as three 0s (no area: never hit),
/// counted. A host build then reads no vertex past the count (Vulkan leaves
/// an index past it undefined).
pub fn rt_indices(from: &[u8], skew: u32, wide: bool, triangles: u32, vertices: u32) -> (Vec<u32>, u32) {
    let word = |at: u32| u32::from_le_bytes(from[at as usize..at as usize + 4].try_into().unwrap());
    let mut out = Vec::with_capacity(triangles as usize * 3);
    let mut past = 0;
    for t in 0..triangles {
        let v: [u32; 3] = std::array::from_fn(|k| {
            let i = t * 3 + k as u32;
            let at = if wide { skew + i * 4 } else { skew + i * 2 };
            let w = word(at & !3);
            if wide { w } else { (w >> ((at & 2) * 8)) & 0xffff }
        });
        if v.iter().any(|&i| i >= vertices) {
            out.extend([0; 3]);
            past += 1;
        } else {
            out.extend(v);
        }
    }
    (out, past)
}

/// The bytes [`rt_indices_cs`] reads for `count` indices of `size` bytes
/// whose first is `skew` bytes past a 4-byte boundary: up to the 4-byte
/// boundary after the last.
pub fn rt_indices_span(skew: u32, count: u32, size: u32) -> u64 {
    (u64::from(skew) + u64::from(count) * u64::from(size)).next_multiple_of(4)
}

/// The host structures' card indices pass (`victory-gpu`'s `host_rt.rs`,
/// `VICTORY_HOST_RT_SKINNED=1`): a geometry whose indices the card writes
/// (the title's hair index pool, `CSGenerateHairIB`) is built from the
/// card's own copy, each index checked against the vertex count there as
/// the CPU checks those it copies ([`rt_indices`]).
///
/// ```hlsl
/// cbuffer Pass : register(b0, space<user>) { uint triangles, vertices, skew, wide; uint to, word, _0, _1; }
/// ByteAddressBuffer from : register(t1, space<root>);
/// RWByteAddressBuffer out : register(u2, space<root>);
/// RWByteAddressBuffer counts : register(u3, space<root>);
/// [numthreads(64, 1, 1)]
/// void main(uint3 id : SV_DispatchThreadID) {
///     uint t = id.x;
///     if (t >= triangles) return;
///     uint3 v;
///     for (uint k = 0; k < 3; k++) {
///         uint i = t * 3 + k;
///         uint at = wide != 0 ? skew + i * 4 : skew + i * 2;
///         uint w = from.Load(at & ~3u);
///         v[k] = wide != 0 ? w : (w >> ((at & 2u) * 8u)) & 0xffffu;
///     }
///     bool past = v.x >= vertices || v.y >= vertices || v.z >= vertices;
///     out.Store3(to + t * 12, past ? uint3(0, 0, 0) : v);
///     if (past) counts.InterlockedAdd(word * 4, 1);
/// }
/// ```
pub fn rt_indices_cs() -> Vec<u8> {
    rt_indices_shader().finish()
}

/// [`rt_indices_cs`] before it is written out: its blocks are the entry,
/// the triangle's (loads, store), the count and the end.
fn rt_indices_shader() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([RT_INDICES_GROUP, 1, 1]);
    s.user_data = RT_INDICES_DWORDS;
    let user = s.user_data_handle();
    let [triangles, vertices, skew, wide] = constants(&mut s, user, 0);
    let [to, word, _, _] = constants(&mut s, user, 1);
    let from = s.root_srv_handle(RT_INDICES_FROM);
    let out = s.root_uav_handle(RT_INDICES_OUT);
    let counts = s.root_uav_handle(RT_INDICES_COUNTS);
    let (i32t, void) = (s.t.i32, s.t.void);
    let ret = res_ret_i32(&mut s);
    let b = s.entry;
    let (tri, count, exit) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let (zero, iu) = (k(&mut s, 0), s.m.undef(i32t));
    let axis = k(&mut s, 0);
    let t = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[axis]);
    let inside = s.m.cmp(b, pred::IULT, t, triangles);
    s.m.terminate(b, Term::CondBr(inside, tri, exit));

    let c = tri;
    let (one, two, three, four, eight) = (k(&mut s, 1), k(&mut s, 2), k(&mut s, 3), k(&mut s, 4), k(&mut s, 8));
    let (not_three, low16) = (k(&mut s, !3), k(&mut s, 0xffff));
    let (one_lane, all3) = (s.m.i8(1), s.m.i8(7));
    let is_wide = s.m.cmp(c, pred::NE, wide, zero);
    let first = s.m.bin(c, Bin::Mul, t, three);
    let mut v = [zero; 3];
    for (n, slot) in v.iter_mut().enumerate() {
        let step = k(&mut s, n as u32);
        let i = s.m.bin(c, Bin::Add, first, step);
        let by4 = s.m.bin(c, Bin::Mul, i, four);
        let by2 = s.m.bin(c, Bin::Mul, i, two);
        let by = s.m.select(c, is_wide, by4, by2);
        let at = s.m.bin(c, Bin::Add, skew, by);
        let aligned = s.m.bin(c, Bin::And, at, not_three);
        let loaded = s.op(c, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[from, aligned, iu, one_lane, four]);
        let w = s.m.extract(c, loaded, 0);
        let half = s.m.bin(c, Bin::And, at, two);
        let shift = s.m.bin(c, Bin::Mul, half, eight);
        let shifted = s.m.bin(c, Bin::LShr, w, shift);
        let narrow = s.m.bin(c, Bin::And, shifted, low16);
        *slot = s.m.select(c, is_wide, w, narrow);
    }
    let mut past = None;
    for &i in &v {
        let over = s.m.cmp(c, pred::IUGE, i, vertices);
        past = Some(match past {
            Some(any) => s.m.bin(c, Bin::Or, any, over),
            None => over,
        });
    }
    let past = past.expect("three indices");
    let kept = v.map(|i| s.m.select(c, past, zero, i));
    let twelve = k(&mut s, 12);
    let offset = s.m.bin(c, Bin::Mul, t, twelve);
    let at = s.m.bin(c, Bin::Add, to, offset);
    let args = [out, at, iu, kept[0], kept[1], kept[2], iu, all3, four];
    s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(c, Term::CondBr(past, count, exit));

    let add_op = k(&mut s, 0);
    let byte = s.m.bin(count, Bin::Shl, word, two);
    s.op(count, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[counts, add_op, byte, iu, iu, one]);
    s.m.terminate(count, Term::Br(exit));
    s.m.terminate(exit, Term::Ret);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    fn parts(code: &[u8]) -> Container<'_> {
        Container::parse(code).unwrap()
    }

    /// Program kind (16 bits up) and shader model 6.6.
    fn program(code: &[u8]) -> [u8; 4] {
        parts(code).part(FourCC::DXIL).unwrap().data[..4].try_into().unwrap()
    }

    fn signature(code: &[u8], fourcc: FourCC) -> Vec<SigElement> {
        match parts(code).part(fourcc) {
            Some(part) => super::super::signature(part.data).unwrap(),
            None => Vec::new(),
        }
    }

    /// The vertex shader reads the vertex id and writes a position; the
    /// pixel shader reads the position and writes depth, which PSV0 says;
    /// neither declares a resource by register (the pixel shader takes its
    /// view from the heap and its slot from the root constant).
    #[test]
    fn the_plane_pass_is_a_vertex_and_a_depth_writing_pixel_shader() {
        let vs = plane_corners_vs();
        assert_eq!(program(&vs), [0x66, 0, 1, 0]);
        let ins = signature(&vs, FourCC::ISG1);
        let outs = signature(&vs, FourCC::OSG1);
        assert_eq!((ins.len(), ins[0].kind, ins[0].comp), (1, 1, 5));
        assert_eq!((outs.len(), outs[0].kind, outs[0].cols), (1, 3, 4));
        for steps in [true, false] {
            let ps = plane_ps(steps);
            assert_eq!(program(&ps), [0x66, 0, 0, 0]);
            let ins = signature(&ps, FourCC::ISG1);
            let outs = signature(&ps, FourCC::OSG1);
            assert_eq!((ins.len(), ins[0].kind), (1, 3));
            assert_eq!((outs.len(), outs[0].kind, outs[0].row), (1, 17, None));
            let psv = parts(&ps).part(FourCC::PSV0).unwrap().data;
            // Runtime info: depth output; pixel stage; one binding (b0).
            assert_eq!((psv[4], psv[4 + 24]), (1, 0));
            assert_eq!(u32::from_le_bytes(psv[52..56].try_into().unwrap()), 1);
            // The view heap is read: SFI0's "resource descriptor heap".
            let sfi0 = parts(&ps).part(FourCC::SFI0).unwrap().data;
            assert_ne!(u64::from_le_bytes(sfi0.try_into().unwrap()) & 0x200_0000, 0);
        }
        assert_ne!(plane_ps(true), plane_ps(false));
    }

    /// The present pass's pixel shader reads the position and writes four
    /// floats to target 0; its one binding is the root constants (b0), the
    /// texture comes from the view heap, read with four loads.
    #[test]
    fn the_present_pass_is_a_pixel_shader_writing_target_0() {
        for clean in [false, true] {
            the_present_pass_writes_target_0(&present_ps(clean));
        }
    }

    fn the_present_pass_writes_target_0(ps: &[u8]) {
        assert_eq!(program(ps), [0x66, 0, 0, 0]);
        let ins = signature(ps, FourCC::ISG1);
        let outs = signature(ps, FourCC::OSG1);
        assert_eq!((ins.len(), ins[0].kind), (1, 3));
        assert_eq!(outs.len(), 1);
        assert_eq!((outs[0].kind, outs[0].comp, outs[0].row, outs[0].cols), (16, 9, Some(0), 4));
        let psv = parts(ps).part(FourCC::PSV0).unwrap().data;
        // Runtime info: no depth output; pixel stage; one binding (b0).
        assert_eq!((psv[4], psv[4 + 24]), (0, 0));
        let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
        assert_eq!(count, 1);
        let word = |k: usize| u32::from_le_bytes(psv[60 + 4 * k..64 + 4 * k].try_into().unwrap());
        assert_eq!([word(0), word(1), word(2), word(3)], [2, super::super::USER_DATA_SPACE, 0, 0]);
        let sfi0 = parts(ps).part(FourCC::SFI0).unwrap().data;
        assert_ne!(u64::from_le_bytes(sfi0.try_into().unwrap()) & 0x200_0000, 0);
    }

    /// `VICTORY_NAN_EXACT`'s guard of the present pass: a NaN or +infinity
    /// texel is 1, -infinity 0, every number (the largest, the denormals,
    /// both zeros, a UNORM picture's 0 to 1) as it is; the guarded shader
    /// is another program, the plain one made by the calls it was.
    #[test]
    fn the_present_guard_takes_a_nan_for_the_brightest() {
        let one = 1f32.to_bits();
        for (bits, want) in [
            (0x7FC0_0000u32, one), // quiet NaN
            (0xFFC0_0000, one),    // negative NaN
            (0x7F80_0001, one),    // signalling NaN
            (0xFFFF_FFFF, one),
            (0x7F80_0000, one), // +infinity
            (0xFF80_0000, 0),   // -infinity
        ] {
            assert_eq!(present_clean(bits), want, "{bits:#010x}");
        }
        for bits in [0, 0x8000_0000, 1, 0x7F7F_FFFF, 0xFF7F_FFFF, one, 0.5f32.to_bits(), (-2f32).to_bits(), 65504f32.to_bits()]
        {
            assert_eq!(present_clean(bits), bits, "{bits:#010x}");
            assert!(!crate::nan_exact::is_nan(bits));
        }
        // What the guard gives is never a NaN or an infinity.
        for e in [0u32, 1, 127, 254, 255] {
            for m in [0u32, 1, 0x40_0000, 0x7F_FFFF] {
                for s in [0u32, 0x8000_0000] {
                    assert!(f32::from_bits(present_clean(s | e << 23 | m)).is_finite());
                }
            }
        }
        let (plain, clean) = (present_ps(false), present_ps(true));
        assert_ne!(plain, clean);
        assert!(clean.len() > plain.len(), "{} {}", clean.len(), plain.len());
        assert_eq!(present_ps(true), clean);
    }

    /// A compute shader of 64 threads with the root constants and the three
    /// root views where the host's root signature puts them.
    #[test]
    fn the_card_compare_is_a_compute_shader_with_root_views() {
        let cs = card_compare_cs();
        assert_eq!(program(&cs), [0x66, 0, 5, 0]);
        let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 24], 5);
        assert_eq!(psv[4 + 36..4 + 48], [64, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        // Bindings: kind, space, low, high, DXIL kind, flags.
        let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
        assert_eq!(count, 4);
        let bindings: Vec<[u32; 5]> = (0..count)
            .map(|n| {
                let at = 60 + 24 * n;
                std::array::from_fn(|k| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap()))
            })
            .collect();
        let space = super::super::ROOT_CBV_SPACE;
        assert_eq!(
            bindings,
            [
                [2, super::super::USER_DATA_SPACE, 0, 0, 13],
                [4, space, 1, 1, 11],
                [7, space, 2, 2, 11],
                [7, space, 3, 3, 11],
            ]
        );
    }

    /// The wide compare: 64 threads, the compare's constants and root views
    /// where the host's one root signature puts them, and a program of its
    /// own (group shared memory, a barrier).
    #[test]
    fn the_wide_card_compare_has_the_compare_s_bindings() {
        let cs = card_compare_wide_cs();
        assert_eq!(program(&cs), [0x66, 0, 5, 0]);
        let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 36..4 + 48], [64, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        let bindings = |cs: &[u8]| -> Vec<[u32; 5]> {
            let psv = parts(cs).part(FourCC::PSV0).unwrap().data;
            let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
            (0..count)
                .map(|n| {
                    let at = 60 + 24 * n;
                    std::array::from_fn(|k| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap()))
                })
                .collect()
        };
        assert_eq!(bindings(&cs), bindings(&card_compare_cs()));
        assert_ne!(cs, card_compare_cs());
        assert_eq!(cs, card_compare_wide_cs());
    }

    /// A small generator of test bytes (xorshift).
    fn bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// The wide compare's threads cut a piece into parts that follow on
    /// each other with no gap, of at most a kilobyte (the last 16 bytes
    /// more), whatever the skew and size.
    #[test]
    fn the_wide_compare_s_parts_cover_a_piece_once() {
        let r = bytes(7, 4096);
        for case in 0..256 {
            let word = |k: usize| u32::from_le_bytes(r[16 * case + 4 * k..16 * case + 4 * k + 4].try_into().unwrap());
            let size = (1 + word(0) % 64) << 16;
            let skew = word(1) % 65536;
            let piece = word(2) % (size >> 16);
            let (lo, hi) = card_piece_bytes(piece, skew, size);
            assert!(lo <= hi && hi - lo <= 65536 + 16, "{piece} {skew} {size}: {lo:#x}..{hi:#x}");
            let mut at = lo;
            for lane in 0..CARD_HASH_THREADS {
                let (from, to) = card_wide_part(lane, lo, hi);
                assert_eq!(from, at);
                assert!(to - from <= CARD_HASH_PART + 16 && (to - from) % 16 == 0);
                at = to;
            }
            assert_eq!(at, hi);
            // A piece past the copy's end (`hi < lo`): no thread reads.
            let (lo, hi) = card_piece_bytes((size >> 16) + 1, skew, size);
            assert!(hi <= lo, "{skew} {size}: {lo:#x}..{hi:#x}");
            for lane in 0..CARD_HASH_THREADS {
                assert_eq!(card_wide_part(lane, lo, hi), (lo, lo), "{skew} {size} lane {lane}");
            }
            assert_eq!(card_hash_wide(&[], lo, hi), card_hash_wide(&[1; 16], lo, hi));
        }
    }

    /// On random bytes both forms see a change of any byte of the piece
    /// and none outside it, and they make different hashes of the same
    /// bytes: a hash one stored must never be compared by the other (the
    /// host uses one program for both for the run).
    #[test]
    fn both_card_hashes_see_every_changed_byte_and_differ_from_each_other() {
        let size = 4u32 << 16;
        let mut now = bytes(0x5eed, size as usize);
        let r = bytes(11, 4096);
        for case in 0..64 {
            let word = |k: usize| u32::from_le_bytes(r[16 * case + 4 * k..16 * case + 4 * k + 4].try_into().unwrap());
            let skew = word(0) % 65536;
            let piece = word(1) % 4;
            let (lo, hi) = card_piece_bytes(piece, skew, size);
            let (one, wide) = (card_hash_one(&now, lo, hi), card_hash_wide(&now, lo, hi));
            assert_ne!(one, wide);
            assert_eq!(wide, card_hash_wide(&now, lo, hi));
            // A byte inside, then one outside (if there is room).
            let inside = (lo + word(2) % (hi - lo)) as usize;
            now[inside] ^= 1 << (word(3) % 8);
            assert_ne!(card_hash_one(&now, lo, hi), one, "case {case}: byte {inside:#x}");
            assert_ne!(card_hash_wide(&now, lo, hi), wide, "case {case}: byte {inside:#x}");
            now[inside] ^= 1 << (word(3) % 8);
            assert_eq!((card_hash_one(&now, lo, hi), card_hash_wide(&now, lo, hi)), (one, wide));
            if hi < size {
                now[hi as usize] ^= 0x80;
                assert_eq!((card_hash_one(&now, lo, hi), card_hash_wide(&now, lo, hi)), (one, wide));
                now[hi as usize] ^= 0x80;
            }
        }
    }

    /// Both forms read the same 16-byte words of a piece, each once, for
    /// any length a piece's bytes have: a first piece cut by the skew, a
    /// last one cut by a size that is no multiple of 64 KiB (the host's
    /// are, but nothing here needs it), lengths that are no multiple of a
    /// kilobyte, widened ones of 64 KiB and 16 bytes, empty ones and
    /// pieces past the end.
    #[test]
    fn both_card_hashes_read_the_same_words_of_any_piece() {
        let one = |lo: u32, hi: u32| (lo..hi).step_by(16).collect::<Vec<u32>>();
        let wide = |lo: u32, hi: u32| {
            let mut words = Vec::new();
            for lane in 0..CARD_HASH_THREADS {
                let (from, to) = card_wide_part(lane, lo, hi);
                words.extend((from..to).step_by(16));
            }
            words
        };
        let r = bytes(23, 16 * 4096);
        for case in 0..4096 {
            let word = |k: usize| u32::from_le_bytes(r[16 * case + 4 * k..16 * case + 4 * k + 4].try_into().unwrap());
            let size = 1 + word(0) % (4 << 16);
            let skew = match case % 4 {
                0 => 0,
                1 => word(1) % 16,
                _ => word(1) % 65536,
            };
            let pieces = (size + skew).div_ceil(65536);
            let piece = word(2) % (pieces + 2);
            let (lo, hi) = card_piece_bytes(piece, skew, size);
            assert_eq!(wide(lo, hi), one(lo, hi), "piece {piece} skew {skew} size {size:#x}: {lo:#x}..{hi:#x}");
            // Any 16-aligned bytes, past a piece's longest too.
            let lo = 16 * (word(3) % 8192);
            let hi = lo + 16 * (word(3) >> 13) % (65536 + 4096);
            assert_eq!(wide(lo, hi), one(lo, hi), "{lo:#x}..{hi:#x}");
        }
        for (lo, hi) in [(0, 0), (0, 16), (0, 1008), (0, 1024), (0, 1040), (16, 65536 + 16), (0, 65536 + 16), (64, 63 * 1024 + 48)] {
            assert_eq!(wide(lo, hi), one(lo, hi), "{lo:#x}..{hi:#x}");
        }
    }

    /// The same kilobyte at another thread's place hashes otherwise: two
    /// parts swapped change the wide hash, though the sum of the parts'
    /// hashes would not see it without each thread's own start.
    #[test]
    fn the_wide_hash_sees_parts_swapped() {
        let mut now = bytes(3, 65536);
        let before = card_hash_wide(&now, 0, 65536);
        let (a, b) = now.split_at_mut(32 * 1024);
        a[..1024].swap_with_slice(&mut b[..1024]);
        assert_ne!(card_hash_wide(&now, 0, 65536), before);
    }

    /// The gather: 32 threads (one wave), its constants and three root
    /// views where the host's root signature puts them.
    #[test]
    fn the_card_gather_is_a_compute_shader_with_root_views() {
        let cs = card_gather_cs();
        assert_eq!(program(&cs), [0x66, 0, 5, 0]);
        let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 36..4 + 40], [32, 0, 0, 0]);
        let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
        let registers: Vec<(u32, u32)> = (0..count)
            .map(|n| {
                let at = 60 + 24 * n;
                let word = |k: usize| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                (word(0), word(2))
            })
            .collect();
        assert_eq!(registers, [(2, 0), (4, 1), (7, 2), (7, 3)]);
        // A 64 KiB piece widened at both ends fits a slot.
        assert!(CARD_GATHER_SLOT >= 65536 + 32 && CARD_GATHER_SLOT % 16 == 0);
    }

    /// The clamp: 64 threads, the record constants and four root views.
    #[test]
    fn the_clamp_is_a_compute_shader_with_root_views() {
        for cs in [clamp_cs(), clamp_fold_cs(), clamp_fold_wave_cs()] {
            the_clamp_has_root_views(&cs);
        }
        // The fold is a program of its own: the plain clamp has no table.
        assert_ne!(clamp_cs(), clamp_fold_cs());
        assert!(clamp_fold_cs().len() > clamp_cs().len());
        // The wave charge is one more, in waves of 32 (PSV0's lane counts),
        // declaring its wave operations (SFI0); the others ask no wave size.
        assert_ne!(clamp_fold_cs(), clamp_fold_wave_cs());
        let lanes = |cs: &[u8]| {
            let psv = parts(cs).part(FourCC::PSV0).unwrap().data;
            let word = |at: usize| u32::from_le_bytes(psv[4 + at..8 + at].try_into().unwrap());
            (word(16), word(20))
        };
        assert_eq!(lanes(&clamp_fold_wave_cs()), (CLAMP_WAVE_LANES, CLAMP_WAVE_LANES));
        assert_eq!(lanes(&clamp_fold_cs()), (0, u32::MAX));
        assert_eq!(lanes(&clamp_cs()), (0, u32::MAX));
        assert_ne!(sfi0(&clamp_fold_wave_cs()) & 0x4000, 0);
        assert_eq!(sfi0(&clamp_fold_cs()) & 0x4000, 0);
    }

    use super::super::bitcode::simt::{Calls, Val, Wave};

    /// What one dispatch of the clamp sees: its record constants, its
    /// source and count views (by word), its slot view and the budget.
    struct Bound<'a> {
        constants: [u32; 8],
        src: &'a dyn Fn(u32) -> u32,
        count: &'a dyn Fn(u32) -> u32,
        dst: &'a mut Vec<u32>,
        budget: &'a mut [u32; 64],
        /// The thread number of lane 0 of the wave that runs.
        base: u32,
        /// The wave that runs, and the waves in the order they first
        /// touched budget word 0.
        wave: usize,
        charged: Vec<usize>,
        /// Another dispatch's charge `(waves, amount, full)`: for each of
        /// `waves`, word 0 charged `amount` (saturating at `full`, as a
        /// record) just before the wave's first compare-and-swap on it, or
        /// with `at_read` just before its first read of it, so the wave
        /// clamp's loop must try again and the serial one starts from it.
        meddle: (Vec<usize>, u32, u32),
        at_read: bool,
        /// The compare-and-swaps on word 0 that found another value.
        retried: u32,
    }

    impl Calls for Bound<'_> {
        fn call(&mut self, lane: usize, name: &str, args: &[Val]) -> Val {
            let view = |h: &Val| {
                assert_eq!(h[2], u64::from(if h[3] == 2 { super::super::USER_DATA_SPACE } else { super::super::ROOT_CBV_SPACE }));
                h[0] as u8
            };
            match name {
                "threadId.i32" => vec![u64::from(self.base + lane as u32)],
                "cbufferLoadLegacy.i32" => {
                    let row = args[2][0] as usize;
                    (0..4).map(|k| u64::from(self.constants[4 * row + k])).collect()
                }
                "binary.i32" => match args[0][0] {
                    39 => vec![args[1][0].max(args[2][0])],
                    40 => vec![args[1][0].min(args[2][0])],
                    op => panic!("binary {op}"),
                },
                "rawBufferLoad.i32" => {
                    let (byte, mask) = (args[2][0] as u32, args[4][0]);
                    assert_eq!(byte % 4, 0);
                    let mut out = vec![0; 5];
                    for (k, word) in out.iter_mut().enumerate().take(4) {
                        if mask & (1 << k) != 0 {
                            let at = byte / 4 + k as u32;
                            *word = u64::from(match view(&args[1]) {
                                CLAMP_SOURCE => (self.src)(at),
                                CLAMP_COUNT => (self.count)(at),
                                v => panic!("a load from view {v}"),
                            });
                        }
                    }
                    out
                }
                "rawBufferStore.i32" => {
                    assert_eq!(view(&args[1]), CLAMP_DEST);
                    let (byte, mask) = (args[2][0] as u32, args[8][0]);
                    for k in 0..4 {
                        if mask & (1 << k) != 0 {
                            self.dst[(byte / 4) as usize + k] = args[4 + k][0] as u32;
                        }
                    }
                    Vec::new()
                }
                "atomicBinOp.i32" | "atomicCompareExchange.i32" => {
                    assert_eq!(view(&args[1]), CLAMP_BUDGET);
                    let cas = name == "atomicCompareExchange.i32";
                    let byte = args[if cas { 2 } else { 3 }][0] as usize;
                    assert_eq!(byte % 4, 0);
                    let word = &mut self.budget[byte / 4];
                    let (waves, amount, full) = &mut self.meddle;
                    let meddled = waves.iter().position(|&w| w == self.wave);
                    if let Some(n) = meddled.filter(|_| byte == 0 && (cas || self.at_read) && *word < *full) {
                        waves.swap_remove(n);
                        *word = if *full - *word <= *amount { *full } else { *word + *amount };
                    }
                    let old = *word;
                    if byte == 0 && !self.charged.contains(&self.wave) {
                        self.charged.push(self.wave);
                    }
                    if byte == 0 && cas && old != args[5][0] as u32 {
                        self.retried += 1;
                    }
                    let v = args[6][0] as u32;
                    *word = if cas {
                        if old == args[5][0] as u32 { v } else { old }
                    } else {
                        match args[2][0] {
                            0 => old.wrapping_add(v),
                            2 => old | v,
                            7 => old.max(v),
                            op => panic!("atomic {op}"),
                        }
                    };
                    vec![u64::from(old)]
                }
                other => panic!("dx.op.{other}"),
            }
        }
    }

    /// Words of the title's memory a record reads: small counts, zeros,
    /// slots of all ones, words past each of the clamp's bounds.
    fn asked_word(seed: u64, at: u32) -> u32 {
        const KEPT: [u32; 19] = [
            0, 1, 2, 3, 7, 64, 600, 65535, 65536, 67440, 1 << 20, (1 << 20) + 1, 1 << 22, (1 << 22) + 1, 1 << 24,
            (1 << 24) + 1, 1 << 26, 0x8000_0000, u32::MAX,
        ];
        let mut h = (seed ^ u64::from(at).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 29;
        match h % 8 {
            0..=3 => KEPT[(h >> 8) as usize % KEPT.len()],
            4..=6 => ((h >> 8) % 3000) as u32,
            _ => (h >> 32) as u32,
        }
    }

    /// A folded dispatch's records: a table of `records` (kinds of every
    /// sort, places in a run), each record's words in the source view.
    fn fold_case(seed: u64, records: u32) -> Vec<u32> {
        let mut table = Vec::new();
        let (mut src, mut dst) = (0, 0);
        for n in 0..records {
            let h = (seed ^ u64::from(n)).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 20;
            let (kind, words) = [(0, 4), (1, 5), (2, 3), (10, 3), (0, 8), (2, 4)][h as usize % 6];
            let place = if h & 64 != 0 { 0 } else { (h >> 7) as u32 % 40 };
            table.extend([src, dst, kind, words | (place << CLAMP_FOLD_LANE_SHIFT)]);
            src += words + (h >> 12) as u32 % 3;
            dst += words;
        }
        table
    }

    /// Runs `module` as one dispatch of `records` records of `table` with
    /// `flags`, from a budget with `spent` charged: the budget and slot
    /// words, the waves in the order they first charged, and the
    /// compare-and-swaps that found another value. Waves are run whole one
    /// after the other in thread order, or with `mix` a step at a time in
    /// an order it picks; with `apart` their lanes never meet again
    /// ([`Wave::apart`]). Another dispatch charges as `meddle` says
    /// ([`Bound::meddle`]).
    #[allow(clippy::too_many_arguments)]
    fn run_clamp(
        module: &super::super::bitcode::Module,
        (seed, table, records): (u64, &[u32], u32),
        flags: u32,
        spent: u32,
        order: Option<&[usize]>,
        mix: Option<u64>,
        apart: bool,
        (meddle, at_read): ((Vec<usize>, u32, u32), bool),
    ) -> ([u32; 64], Vec<u32>, Vec<usize>, u32) {
        let src = |at: u32| asked_word(seed, at);
        let count = |at: u32| table.get(at as usize).copied().expect("a load inside the table");
        let mut dst = vec![0xA5A5_0000; table.len() * 2 + 64];
        let mut budget = [0; 64];
        budget[0] = spent;
        let mut bound = Bound {
            constants: [0, 0, records, 0, flags | CLAMP_FOLD, 0, 0, 0],
            src: &src,
            count: &count,
            dst: &mut dst,
            budget: &mut budget,
            base: 0,
            wave: 0,
            charged: Vec::new(),
            meddle,
            at_read,
            retried: 0,
        };
        let lanes = CLAMP_WAVE_LANES as usize;
        let new_wave = |m| if apart { Wave::apart(m, lanes) } else { Wave::new(m, lanes) };
        let waves = (records.div_ceil(64) * 2) as usize;
        let default: Vec<usize> = (0..waves).collect();
        let order = order.unwrap_or(&default);
        match mix {
            None => {
                for &w in order {
                    (bound.base, bound.wave) = (w as u32 * CLAMP_WAVE_LANES, w);
                    new_wave(module).run(module, &mut bound);
                }
            }
            Some(mut dice) => {
                let mut running: Vec<(usize, Wave)> = order.iter().map(|&w| (w, new_wave(module))).collect();
                while !running.is_empty() {
                    dice ^= dice << 13;
                    dice ^= dice >> 7;
                    dice ^= dice << 17;
                    let pick = dice as usize % running.len();
                    let (w, wave) = &mut running[pick];
                    (bound.base, bound.wave) = (*w as u32 * CLAMP_WAVE_LANES, *w);
                    if wave.step(module, &mut bound) {
                        running.swap_remove(pick);
                    }
                }
            }
        }
        let (charged, retried) = (std::mem::take(&mut bound.charged), bound.retried);
        (budget, dst, charged, retried)
    }

    /// The budget's words both clamps write: all but the wave counts.
    fn shared_words(b: &[u32; 64]) -> Vec<u32> {
        let mut words = b[..CLAMP_ALL_WORDS].to_vec();
        words[CLAMP_WAVE_AT..CLAMP_WAVE_AT + CLAMP_WAVE_WORDS].fill(0);
        words
    }

    /// The folded clamp that charges once a wave decides as the folded
    /// clamp that charges once a record, lanes in lane order: run on their
    /// emitted programs (the module before and after the clean-up), the
    /// same budget words, notes, tally and slot words, over records of
    /// every kind with words past every bound (u32 extremes), budgets
    /// spent to every degree (2^27, 2^28 and 2^31; none, half, all but a
    /// record's worth, all), and dispatches whose last waves have lanes past
    /// the records (no lanes at all, or one). An over-budget record is still
    /// left empty. Waves run whole in thread order, in reverse, and a step
    /// at a time interleaved: each time as once-a-record lanes in the order
    /// the waves charged. In half the cases another dispatch charges the
    /// budget between some waves' read of it and their compare-and-swap
    /// (the loop tries again: as the serial lanes starting from that
    /// charge); some of those charges spend it.
    #[test]
    fn the_wave_charge_decides_as_lanes_one_after_the_other() {
        let serial = clamp_shader(true, false).m;
        let mut cleaned_serial = clamp_shader(true, false).m;
        cleaned_serial.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
        let wave = clamp_shader(true, true).m;
        let mut cleaned = clamp_shader(true, true).m;
        cleaned.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
        let mut dice = 0x5EED_0A5Eu64;
        let mut roll = |n: u64| {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            dice % n
        };
        let (mut emptied, mut fitted, mut waves_charged, mut retried) = (0, 0, 0, 0);
        for case in 0..160 {
            let records = [1, 2, 31, 32, 33, 63, 64, 65, 96, 100, 129, 200][roll(12) as usize];
            let table = fold_case(case * 7919 + 1, records);
            let mut flags = 0;
            for bit in [2, CLAMP_POOL, CLAMP_STRICT, CLAMP_TALLY, CLAMP_WHOLE] {
                if roll(2) == 0 {
                    flags |= bit;
                }
            }
            let power = [0, 28, 31][roll(3) as usize];
            flags |= power << CLAMP_BUDGET_SHIFT;
            let full: u32 = 1 << if power == 0 { CLAMP_BUDGET_POWER } else { power };
            let spent = [0, 0, full / 2, full - (1 << 26), full - (1 << 20), full - 5000, full - 1, full][roll(8) as usize];
            let case_in = (case, &table[..], records);
            let waves = (records.div_ceil(64) * 2) as usize;
            let reverse: Vec<usize> = (0..waves).rev().collect();
            let meddled: Vec<usize> = if !case.is_multiple_of(2) { (0..waves).filter(|w| !(w + case as usize / 2).is_multiple_of(3)).collect() } else { Vec::new() };
            let amount = [1, 5000, 1 << 20, 1 << 26, full][roll(5) as usize];
            let meddle = (meddled, amount, full);
            for (order, mix) in [(None, None), (Some(&reverse[..]), None), (None, Some(case + 3))] {
                for module in [&wave, &cleaned] {
                    let (got, got_dst, charged, tried) = run_clamp(module, case_in, flags, spent, order, mix, false, (meddle.clone(), false));
                    retried += tried;
                    // Once a record, lanes in lane order, waves in the order
                    // the wave clamp's charged, then the rest.
                    let mut serial_order = charged.clone();
                    serial_order.extend(order.map_or_else(|| (0..waves).collect(), |o| o.to_vec()).into_iter().filter(|w| !charged.contains(w)));
                    for reference in [&serial, &cleaned_serial] {
                        let (want, want_dst, ..) = run_clamp(reference, case_in, flags, spent, Some(&serial_order), None, false, (meddle.clone(), true));
                        assert_eq!(shared_words(&got), shared_words(&want), "case {case} flags {flags:#x} spent {spent} order {order:?} mix {mix:?}");
                        assert!(got_dst == want_dst, "case {case}: slot words differ");
                        assert_eq!(want[CLAMP_WAVE_AT..CLAMP_WAVE_AT + CLAMP_WAVE_WORDS], [0; CLAMP_WAVE_WORDS]);
                    }
                    // Its own counts: the waves that charged, once each; the
                    // records left empty are those the notes' last word has.
                    assert!(got[CLAMP_WAVE_AT] as usize == charged.len() && charged.len() <= waves);
                    // The lanes met again: no part counted.
                    assert_eq!(got[CLAMP_WAVE_AT + 3], 0);
                    assert_eq!(got[CLAMP_WAVE_AT + 2], got[CLAMP_WORDS - 1]);
                    assert!(got[CLAMP_WAVE_AT + 1] >= got[CLAMP_WAVE_AT + 2] && got[CLAMP_WAVE_AT + 1] <= records);
                    assert!(got[0] <= full.max(spent));
                    emptied += got[CLAMP_WORDS - 1];
                    fitted += got[CLAMP_WAVE_AT + 1] - got[CLAMP_WAVE_AT + 2];
                    waves_charged += got[CLAMP_WAVE_AT];
                }
            }
        }
        // The cases hold records a spent budget left empty, records that ran
        // and compare-and-swaps tried again.
        assert!(emptied > 100 && fitted > 1000 && waves_charged > 100 && retried > 50, "{emptied} {fitted} {waves_charged} {retried}");
    }

    /// At the widest: 32 lanes each charging 2^26 (draws of 2^24 vertices
    /// and 4 instances) sum to 2^31, a budget of 2^31 exactly. From an
    /// empty budget all run and the budget is full; one unit spent before,
    /// the last lane does not fit and runs empty, as lanes one after the
    /// other decide: no sum wrapped.
    #[test]
    fn a_full_wave_of_the_largest_records_does_not_wrap() {
        let table: Vec<u32> = (0..32).flat_map(|n| [0, 4 * n, 0, 4]).collect();
        let module = clamp_shader(true, true).m;
        let serial = clamp_shader(true, false).m;
        let flags = CLAMP_STRICT | CLAMP_TALLY | (31 << CLAMP_BUDGET_SHIFT);
        for (spent, empty) in [(0u32, 0u32), (1, 1), ((1 << 26) + 1, 2), (1 << 31, 32), (u32::MAX, 32)] {
            let src = |at: u32| [1 << 24, 4, 0, 0][at as usize % 4];
            let count = |at: u32| table[at as usize];
            let mut got = Vec::new();
            for m in [&module, &serial] {
                let mut dst = vec![7; 32 * 4];
                let mut budget = [0; 64];
                budget[0] = spent;
                let mut bound = Bound {
                    constants: [0, 0, 32, 0, flags | CLAMP_FOLD, 0, 0, 0],
                    src: &src,
                    count: &count,
                    dst: &mut dst,
                    budget: &mut budget,
                    base: 0,
                    wave: 0,
                    charged: Vec::new(),
                    meddle: (Vec::new(), 0, 0),
                    at_read: false,
                    retried: 0,
                };
                Wave::new(m, 32).run(m, &mut bound);
                Wave::new(m, 32).run(m, &mut Bound { base: 32, ..bound });
                got.push((shared_words(&budget), dst));
            }
            assert_eq!(got[0], got[1], "spent {spent}");
            let (words, dst) = &got[0];
            assert_eq!(words[CLAMP_WORDS - 1], empty, "spent {spent}");
            let ran = (0..32).filter(|n| dst[4 * n] == 1 << 24 && dst[4 * n + 1] == 4).count() as u32;
            assert_eq!(ran, 32 - empty);
            assert_eq!(words[0], spent.max(1 << 31));
        }
    }

    /// Where a wave's lanes would not meet again after its first lane's
    /// charge (a driver that does not bring them back together), the
    /// others read the budget as spent: each of their records that costs
    /// anything runs empty, none runs that was not charged, and they say
    /// so, in the records left empty and in the wave words' last (one for
    /// each such part). The first lane decides for its own record as
    /// before and the budget is charged for the whole wave: the cap only
    /// gets tighter. Draws of known costs, some nothing, in partial waves;
    /// budgets empty, all but a little spent, and spent.
    #[test]
    fn lanes_that_never_meet_again_run_their_records_empty() {
        let mut cleaned = clamp_shader(true, true).m;
        cleaned.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
        let wave = clamp_shader(true, true).m;
        let full = 1u32 << CLAMP_BUDGET_POWER;
        let flags = CLAMP_STRICT | CLAMP_TALLY;
        let mut dice = 0x000A_9A47u64;
        let mut roll = |n: u64| {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            dice % n
        };
        let mut parts_seen = 0;
        for case in 0..48 {
            let records = [1, 2, 31, 32, 33, 64, 70][case % 7];
            let asked: Vec<[u32; 2]> = (0..records).map(|_| [roll(3000) as u32, roll(4) as u32]).collect();
            let table: Vec<u32> = (0..records).flat_map(|n| [4 * n, 4 * n, 0, 4]).collect();
            let src = |at: u32| asked.get(at as usize / 4).map_or(0, |a| [a[0], a[1], 0, 0][at as usize % 4]);
            let count = |at: u32| table[at as usize];
            let spent = [0, full - 3000, full][case % 3];
            // What it should do: waves in thread order.
            let cost = |n: usize| asked[n][0] * asked[n][1];
            let (mut word, mut empty, mut ran, mut parts) = (spent, vec![false; records as usize], 0, 0);
            for lanes in (0..records as usize).collect::<Vec<_>>().chunks(32) {
                let total: u32 = lanes.iter().map(|&n| cost(n)).sum();
                let before = if total != 0 && word < full {
                    let before = word;
                    word = if full - word <= total { full } else { word + total };
                    before
                } else {
                    full.max(word)
                };
                let lead = lanes[0];
                empty[lead] = cost(lead) != 0 && (before >= full || full - before < cost(lead));
                ran += u32::from(cost(lead) != 0 && !empty[lead]);
                for &n in &lanes[1..] {
                    empty[n] = cost(n) != 0;
                }
                parts += u32::from(lanes.len() > 1);
            }
            let emptied = empty.iter().filter(|&&e| e).count() as u32;
            for m in [&wave, &cleaned] {
                let mut dst = vec![7; 4 * records as usize + 64];
                let mut budget = [0; 64];
                budget[0] = spent;
                let mut bound = Bound {
                    constants: [0, 0, records, 0, flags | CLAMP_FOLD, 0, 0, 0],
                    src: &src,
                    count: &count,
                    dst: &mut dst,
                    budget: &mut budget,
                    base: 0,
                    wave: 0,
                    charged: Vec::new(),
                    meddle: (Vec::new(), 0, 0),
                    at_read: false,
                    retried: 0,
                };
                for w in 0..(records.div_ceil(64) * 2) {
                    (bound.base, bound.wave) = (w * CLAMP_WAVE_LANES, w as usize);
                    Wave::apart(m, CLAMP_WAVE_LANES as usize).run(m, &mut bound);
                }
                assert_eq!(budget[0], word, "case {case}");
                assert_eq!([budget[CLAMP_WORDS - 1], budget[CLAMP_WAVE_AT + 2]], [emptied; 2], "case {case}");
                assert_eq!(budget[CLAMP_WAVE_AT + 3], parts, "case {case}");
                assert_eq!(budget[CLAMP_TALLY_AT], ran, "case {case}");
                for (n, a) in asked.iter().enumerate() {
                    let want = if empty[n] { [0, 0] } else { *a };
                    assert_eq!(dst[4 * n..4 * n + 2], want, "case {case} record {n}");
                }
            }
            parts_seen += parts;
        }
        assert!(parts_seen > 20);
    }

    /// Runs `module` (with `fold`, a folded clamp) over `records` of `kind`,
    /// 12 bytes each, with `flags`: the words written for each record and
    /// the budget's words.
    fn run_records(module: &super::super::bitcode::Module, fold: bool, kind: u32, records: &[[u32; 3]], flags: u32) -> (Vec<[u32; 3]>, [u32; 64]) {
        let n = records.len() as u32;
        let words: Vec<u32> = records.iter().flatten().copied().collect();
        let table: Vec<u32> = (0..n).flat_map(|i| [3 * i, 3 * i, kind, 3]).collect();
        let src = |at: u32| words[at as usize];
        let count = |at: u32| table[at as usize];
        let mut dst = vec![0xA5A5_0000; 3 * records.len() + 64];
        let mut budget = [0; 64];
        let fold_bit = if fold { CLAMP_FOLD } else { 0 };
        let mut bound = Bound {
            constants: [kind, 12, n, 0, flags | fold_bit, 0, 0, 0],
            src: &src,
            count: &count,
            dst: &mut dst,
            budget: &mut budget,
            base: 0,
            wave: 0,
            charged: Vec::new(),
            meddle: (Vec::new(), 0, 0),
            at_read: false,
            retried: 0,
        };
        for w in 0..n.div_ceil(64) * 2 {
            (bound.base, bound.wave) = (w * CLAMP_WAVE_LANES, w as usize);
            Wave::new(module, CLAMP_WAVE_LANES as usize).run(module, &mut bound);
        }
        let out = (0..records.len()).map(|i| [dst[3 * i], dst[3 * i + 1], dst[3 * i + 2]]).collect();
        (out, budget)
    }

    /// A dispatch or mesh dispatch record whose bounded group counts hold a
    /// 0 beside a count that is not 0 runs nothing. With [`CLAMP_WHOLE`]
    /// every emitted clamp (plain, folded, folded charging once a wave)
    /// writes it (0, 0, 0); without, it keeps its counts as before. Either
    /// way it is counted by kind and dimension in the words from
    /// [`CLAMP_ZERO_AT`] and not among the cut records. Records without a
    /// zero, or all zero, are written and noted as before.
    #[test]
    fn a_zero_dimension_beside_another_is_written_wholly_empty() {
        // Kind, asked, written with the bit, without it, the zero word.
        type Case = (u32, [u32; 3], [u32; 3], [u32; 3], Option<usize>);
        let cases: [Case; 14] = [
            (2, [5, 0, 3], [0; 3], [5, 0, 3], Some(1)),
            (2, [0, 4, 1], [0; 3], [0, 4, 1], Some(0)),
            (2, [9, 1, 0], [0; 3], [9, 1, 0], Some(1)),
            (2, [70000, 0, 1], [0; 3], [65535, 0, 1], Some(1)),
            (2, [0, 0, 0], [0; 3], [0; 3], None),
            (2, [7, 2, 1], [7, 2, 1], [7, 2, 1], None),
            (2, [70000, 2, 1], [65535, 2, 1], [65535, 2, 1], None),
            (10, [40, 0, 1], [0; 3], [40, 0, 1], Some(3)),
            (10, [40, 1, 0], [0; 3], [40, 1, 0], Some(3)),
            (10, [0, 1, 1], [0; 3], [0, 1, 1], Some(2)),
            (10, [0, 5, 0], [0; 3], [0, 1, 0], Some(2)),
            (10, [40, 2, 1], [40, 1, 1], [40, 1, 1], None),
            (10, [12, 1, 1], [12, 1, 1], [12, 1, 1], None),
            (10, [0, 0, 0], [0; 3], [0; 3], None),
        ];
        let modules = [(clamp_shader(false, false).m, false), (clamp_shader(true, false).m, true), (clamp_shader(true, true).m, true)];
        for (module, fold) in &modules {
            for whole in [true, false] {
                let flags = if whole { CLAMP_WHOLE } else { 0 };
                for kind in [2, 10] {
                    let of: Vec<&Case> = cases.iter().filter(|c| c.0 == kind).collect();
                    let asked: Vec<[u32; 3]> = of.iter().map(|c| c.1).collect();
                    let (out, budget) = run_records(module, *fold, kind, &asked, flags);
                    for (c, got) in of.iter().zip(&out) {
                        assert_eq!(*got, if whole { c.2 } else { c.3 }, "fold {fold} whole {whole} {:?}", c.1);
                    }
                    let mut want = [0u32; 4];
                    for c in &of {
                        if let Some(z) = c.4 {
                            want[z] += 1;
                        }
                    }
                    assert_eq!(budget[CLAMP_ZERO_AT..CLAMP_ALL_WORDS], want, "fold {fold} whole {whole} kind {kind}");
                    // The cut ones only: 70000x2x1 (6), 40x2x1 (9).
                    let cut = if kind == 2 { [1, 0, 0, 0] } else { [0, 0, 0, 1] };
                    assert_eq!(budget[6..10], cut, "fold {fold} whole {whole} kind {kind}");
                    assert_eq!(budget[CLAMP_TALLY_AT..CLAMP_ZERO_AT], [0; CLAMP_TALLY_WORDS]);
                }
            }
        }
        assert_eq!(CLAMP_WHOLE & (1 | 2 | CLAMP_POOL | CLAMP_STRICT | CLAMP_TALLY | CLAMP_FOLD | (31 << CLAMP_BUDGET_SHIFT)), 0);
    }

    /// The six clamps a mesh rule is checked on: plain, folded, folded
    /// charging once a wave, each before and after the module's clean-up;
    /// with `mesh_x` those of [`clamp_mesh_x_cs`]. Each with whether it
    /// folds.
    fn clamp_modules(mesh_x: bool) -> Vec<(super::super::bitcode::Module, bool)> {
        let mut modules = Vec::new();
        for (fold, wave) in [(false, false), (true, false), (true, true)] {
            modules.push((clamp_shader_as(fold, wave, mesh_x).m, fold));
            let mut cleaned = clamp_shader_as(fold, wave, mesh_x).m;
            cleaned.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
            modules.push((cleaned, fold));
        }
        modules
    }

    /// `VICTORY_MESH_X`: every clamp of [`clamp_mesh_x_cs`] runs a mesh
    /// record whose x is from 1 to 65,535 as x by 1 by 1, whatever y and z
    /// hold, counting those it changed (a 0 in y or z) in
    /// [`CLAMP_MESH_X_AT`] and nowhere else; a record of more than 65,535
    /// groups beside a 0 in y or z runs nothing, as without the rule (the
    /// zero dimension's word, and with [`CLAMP_WHOLE`] wholly empty: never
    /// the 65,535 groups its x is cut to); (x, 1, 1) past 65,535 is still
    /// cut to 65,535, a record left empty as unfilled (ahead past 65,535,
    /// strict past 2^22) still is, a record of 0 groups in x is counted
    /// and with [`CLAMP_WHOLE`] written wholly empty as before, and each
    /// record charges 128 a group it runs. Strict on and off, ahead or
    /// not, the launch guard's bit set or not.
    #[test]
    fn mesh_records_count_by_x_alone() {
        const FAR: u32 = (1 << 22) + 1;
        // Asked; then (written, note word) not ahead and not strict, strict
        // alone, and ahead (strict or not). Written is what the record
        // keeps without the launch guard's bit: with it, a record noted
        // as a zero dimension (`past`) is written (0, 0, 0).
        type Rule = ([u32; 3], usize);
        type Case = ([u32; 3], Rule, Rule, Rule);
        let all = |written: [u32; 3], note: usize| ((written, note), (written, note), (written, note));
        let (at, past) = (CLAMP_MESH_X_AT, CLAMP_ZERO_AT + 3);
        let cases: Vec<Case> = [
            ([0, 0, 0], all([0; 3], 0)),
            ([40, 0, 0], all([40, 1, 1], at)),
            ([40, 1, 1], all([40, 1, 1], 0)),
            ([40, 0, 5], all([40, 1, 1], at)),
            ([40, 5, 0], all([40, 1, 1], at)),
            ([40, 1, 0], all([40, 1, 1], at)),
            ([40, 0, 1], all([40, 1, 1], at)),
            ([1, 0, 0], all([1, 1, 1], at)),
            ([65535, 0, 0], all([65535, 1, 1], at)),
            ([40, 2, 1], all([40, 1, 1], 9)),
            ([40, 7, 9], all([40, 1, 1], 9)),
            // Past 65,535 beside a 0: nothing runs, as without the rule.
            ([70000, 0, 0], (([65535, 0, 0], past), ([65535, 0, 0], past), ([0; 3], 8))),
            ([65536, 0, 3], (([65535, 0, 1], past), ([65535, 0, 1], past), ([0; 3], 8))),
            ([65536, 1, 0], (([65535, 1, 0], past), ([65535, 1, 0], past), ([0; 3], 8))),
            ([70000, 1, 1], (([65535, 1, 1], 9), ([65535, 1, 1], 9), ([0; 3], 8))),
            ([1 << 22, 0, 0], (([65535, 0, 0], past), ([65535, 0, 0], past), ([0; 3], 8))),
            ([FAR, 0, 0], (([65535, 0, 0], past), ([0; 3], 8), ([0; 3], 8))),
            ([u32::MAX, 0, 0], (([65535, 0, 0], past), ([0; 3], 8), ([0; 3], 8))),
            ([u32::MAX; 3], (([65535, 1, 1], 9), ([0; 3], 8), ([0; 3], 8))),
        ]
        .into_iter()
        .map(|(asked, (loose, strict, ahead))| (asked, loose, strict, ahead))
        .collect();
        // 0 groups in x: its counts and its word, as before (0, 0, 0 with
        // the launch guard's bit).
        let zero_x: [([u32; 3], [u32; 3]); 4] = [([0, 1, 1], [0, 1, 1]), ([0, 5, 0], [0, 1, 0]), ([0, 0, 9], [0, 0, 1]), ([0, 1, 0], [0, 1, 0])];
        for (module, fold) in &clamp_modules(true) {
            for flags in [0, CLAMP_STRICT, 2, 2 | CLAMP_STRICT, 2 | CLAMP_POOL] {
                for whole in [0, CLAMP_WHOLE] {
                    let flags = flags | whole | CLAMP_TALLY | (31 << CLAMP_BUDGET_SHIFT);
                    let rule = |c: &Case| if flags & 2 != 0 { c.3 } else if flags & CLAMP_STRICT != 0 { c.2 } else { c.1 };
                    let mut asked: Vec<[u32; 3]> = cases.iter().map(|c| c.0).collect();
                    asked.extend(zero_x.iter().map(|z| z.0));
                    let (out, budget) = run_records(module, *fold, 10, &asked, flags);
                    let mut want = [0u32; 64];
                    let (mut ran, mut largest, mut left) = (0, 0, 0);
                    for (c, got) in cases.iter().zip(&out) {
                        let (kept, note) = rule(c);
                        let written = if note == past && whole != 0 { [0; 3] } else { kept };
                        assert_eq!(*got, written, "fold {fold} flags {flags:#x} {:?}", c.0);
                        // No launch with a zero dimension beside another,
                        // but of a record past 65,535 without the guard's
                        // bit, which runs nothing as it did; and nothing
                        // runs that asked for more than 65,535 beside a 0.
                        assert!(*got == [0; 3] || got.iter().all(|&g| g != 0) || (note == past && whole == 0));
                        let groups = written[0] * written[1] * written[2];
                        assert!(groups == 0 || c.0[0] <= 65535 || (c.0[1] != 0 && c.0[2] != 0), "{:?} runs {groups}", c.0);
                        want[note] += u32::from(note != 0);
                        want[0] += groups * 128;
                        ran += u32::from(groups != 0);
                        largest = largest.max(groups * 128);
                        left += u32::from(note == past);
                        // The diagnostics of what was asked, as before.
                        let asked_x = if note == 8 { 0 } else { c.0[0] };
                        want[1] = want[1].max(asked_x);
                        want[2] += asked_x.min(1 << 24);
                    }
                    for ((_, kept), got) in zero_x.iter().zip(&out[cases.len()..]) {
                        assert_eq!(*got, if whole != 0 { [0; 3] } else { *kept }, "fold {fold} flags {flags:#x}");
                    }
                    want[CLAMP_ZERO_AT + 2] = zero_x.len() as u32;
                    // The tally: mesh dispatches' records, largest, work.
                    (want[CLAMP_TALLY_AT + 2], want[CLAMP_TALLY_AT + 5], want[CLAMP_TALLY_AT + 8]) = (ran, largest, want[0]);
                    assert_eq!(shared_words(&budget), want[..CLAMP_ALL_WORDS], "fold {fold} flags {flags:#x}");
                    // The word of a 0 in y or z beside an x: the records
                    // past 65,535 alone, and those unless ahead.
                    assert_eq!(budget[past], left);
                    assert_eq!(left, if flags & 2 != 0 { 0 } else if flags & CLAMP_STRICT != 0 { 4 } else { 6 });
                    assert_eq!(budget[CLAMP_ALL_WORDS..], [0; 64 - CLAMP_ALL_WORDS]);
                }
            }
        }
        // The same records in today's clamps, the launch guard's bit set:
        // each with a 0 in y or z beside its x is written (0, 0, 0), and
        // the new word stays 0.
        for (module, fold) in &clamp_modules(false) {
            let (out, budget) = run_records(module, *fold, 10, &[[40, 0, 0], [40, 0, 5], [70000, 0, 0], [40, 1, 1]], CLAMP_WHOLE);
            assert_eq!(out, [[0; 3], [0; 3], [0; 3], [40, 1, 1]]);
            assert_eq!((budget[CLAMP_ZERO_AT + 3], budget[CLAMP_MESH_X_AT], budget[0]), (3, 0, 40 * 128));
        }
    }

    /// Words a mesh rule is tried on: many zeros and ones, the bounds and
    /// the words past them, small counts, any 32 bits.
    fn mesh_word(seed: u64, at: u32) -> u32 {
        const KEPT: [u32; 14] = [0, 0, 0, 1, 1, 2, 5, 65535, 65536, 70000, 1 << 22, (1 << 22) + 1, 1 << 26, u32::MAX];
        let mut h = (seed ^ u64::from(at).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 29;
        match h % 8 {
            0..=2 => KEPT[(h >> 8) as usize % KEPT.len()],
            3..=5 => ((h >> 8) % 3) as u32,
            6 => ((h >> 8) % 3000) as u32,
            _ => (h >> 32) as u32,
        }
    }

    /// One dispatch of `module` over the records of `table` (as a fold's:
    /// first source word, first slot word, kind, words; a plain clamp takes
    /// `plain`, its one kind and its records' words, the records one after
    /// the other from word 0) reading `src`, from a budget with `spent`
    /// charged, waves in thread order: the budget's words and the slots.
    fn run_table(module: &super::super::bitcode::Module, plain: Option<(u32, u32)>, table: &[u32], src: &dyn Fn(u32) -> u32, flags: u32, spent: u32) -> ([u32; 64], Vec<u32>) {
        let records = (table.len() / 4) as u32;
        // A plain clamp's count view is the source records (no count's bit).
        let count = |at: u32| if plain.is_some() { src(at) } else { table[at as usize] };
        let mut dst = vec![0xA5A5_0000; table.len() * 2 + 64];
        let mut budget = [0; 64];
        budget[0] = spent;
        let constants = match plain {
            Some((kind, words)) => [kind, 4 * words, records, 0, flags, 0, 0, 0],
            None => [0, 0, records, 0, flags | CLAMP_FOLD, 0, 0, 0],
        };
        let mut bound = Bound {
            constants,
            src,
            count: &count,
            dst: &mut dst,
            budget: &mut budget,
            base: 0,
            wave: 0,
            charged: Vec::new(),
            meddle: (Vec::new(), 0, 0),
            at_read: false,
            retried: 0,
        };
        for w in 0..records.div_ceil(64) * 2 {
            (bound.base, bound.wave) = (w * CLAMP_WAVE_LANES, w as usize);
            Wave::new(module, CLAMP_WAVE_LANES as usize).run(module, &mut bound);
        }
        (budget, dst)
    }

    /// The clamps of [`clamp_mesh_x_cs`] are today's clamps but for the
    /// rule. Over records of every kind with words past every bound, with
    /// every flag the host sets (a count's and the tally's aside, strict
    /// on and off), budgets of 2^27, 2^28 and 2^31 spent to every degree:
    ///
    /// - draw and dispatch records alone (a plain clamp's list of one
    ///   kind): the slots and every budget word are those of today's clamp
    ///   over the same records, and the new word stays 0;
    /// - any records (mesh ones too, alone or folded among the others):
    ///   the slots, the budget, the tally and the notes are those of
    ///   today's clamp over the records with each mesh record of an x from
    ///   1 to 65,535 and a 0 in y or z rewritten (x, 1, 1), that is, such
    ///   a record is clamped, charged and left empty by a spent budget
    ///   exactly as an (x, 1, 1) record is today; only its note differs:
    ///   the new word counts each one. A mesh record of more than 65,535
    ///   groups beside a 0 in y or z is today's, word for word.
    #[test]
    fn the_x_alone_clamps_are_the_clamps_but_for_those_mesh_records() {
        let (ours, theirs) = (clamp_modules(true), clamp_modules(false));
        let mut dice = 0x00E5_4A11u64;
        let mut roll = |n: u64| {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            dice % n
        };
        let (mut changed_all, mut past_all, mut unchanged_kinds, mut differed, mut emptied) = (0, 0, 0, 0, 0);
        for case in 0..120u64 {
            let records = [1, 2, 31, 32, 33, 64, 65, 100, 129][roll(9) as usize];
            let seed = case * 6151 + 5;
            let mut flags = 0;
            for bit in [2, CLAMP_POOL, CLAMP_STRICT, CLAMP_TALLY, CLAMP_WHOLE] {
                if roll(2) == 0 {
                    flags |= bit;
                }
            }
            let power = [0, 28, 31][roll(3) as usize];
            flags |= power << CLAMP_BUDGET_SHIFT;
            let full: u32 = 1 << if power == 0 { CLAMP_BUDGET_POWER } else { power };
            let spent = [0, 0, 0, full / 2, full - (1 << 23), full - 5000, full][roll(7) as usize];
            for ((module, fold), (reference, _)) in ours.iter().zip(&theirs) {
                // A fold's table of every kind; a plain clamp's one kind.
                let kinds: &[Option<(u32, u32)>] = if *fold { &[None] } else { &[Some((0, 4)), Some((1, 5)), Some((2, 3)), Some((10, 3)), Some((10, 4))] };
                for &plain in kinds {
                    let table = match plain {
                        Some((kind, words)) => (0..records).flat_map(|n| [words * n, words * n, kind, words]).collect(),
                        None => fold_case(seed, records),
                    };
                    let src = |at: u32| mesh_word(seed, at);
                    // The mesh records the rule changes, and the same
                    // records with those rewritten (x, 1, 1).
                    let mut rewritten = std::collections::HashMap::new();
                    // (Within 65,535 none is left empty as unfilled.)
                    let (mut changed, mut past) = (0, 0);
                    for record in table.chunks(4) {
                        let (first, kind) = (record[0], record[2]);
                        let [x, y, z] = [0, 1, 2].map(|k| src(first + k));
                        if kind > 2 && x != 0 && (y == 0 || z == 0) {
                            if x <= 65535 {
                                rewritten.insert(first + 1, 1);
                                rewritten.insert(first + 2, 1);
                                changed += 1;
                            } else {
                                past += 1;
                            }
                        }
                    }
                    let as_x11 = |at: u32| rewritten.get(&at).copied().unwrap_or_else(|| src(at));
                    let (got, got_dst) = run_table(module, plain, &table, &src, flags, spent);
                    let (was, was_dst) = run_table(reference, plain, &table, &src, flags, spent);
                    let (mut want, want_dst) = run_table(reference, plain, &table, &as_x11, flags, spent);
                    assert_eq!(want[CLAMP_MESH_X_AT], 0);
                    assert_eq!(was[CLAMP_MESH_X_AT], 0);
                    want[CLAMP_MESH_X_AT] = changed;
                    let said = format!("case {case} fold {fold} plain {plain:?} flags {flags:#x} spent {spent}");
                    assert_eq!(got, want, "{said}");
                    assert!(got_dst == want_dst, "{said}: slot words differ");
                    assert!(got[0] <= full.max(spent), "{said}");
                    if changed == 0 {
                        // Nothing for the rule: today's clamp, word for word.
                        assert_eq!(got, was, "{said}");
                        assert!(got_dst == was_dst, "{said}: slot words differ");
                    }
                    if matches!(plain, Some((0..=2, _))) {
                        assert_eq!((changed, got[CLAMP_MESH_X_AT]), (0, 0), "{said}");
                        unchanged_kinds += 1;
                    }
                    differed += u32::from(got_dst != was_dst);
                    changed_all += changed;
                    past_all += past;
                    emptied += got[CLAMP_WORDS - 1];
                }
            }
        }
        // The cases hold many records the rule changed, many past 65,535
        // beside a 0 that it left as they were, lists it left as they were,
        // lists whose slots it changed and records a spent budget left empty.
        assert!(
            changed_all > 2000 && past_all > 200 && unchanged_kinds > 500 && differed > 300 && emptied > 500,
            "{changed_all} {past_all} {unchanged_kinds} {differed} {emptied}"
        );
    }

    /// The clamps of [`clamp_mesh_x_cs`] are programs of their own with the
    /// clamps' bindings, group size and wave size; the clamps without the
    /// rule are other programs, as they were.
    #[test]
    fn the_x_alone_clamps_are_programs_of_their_own() {
        for (fold, wave) in [(false, false), (true, false), (true, true)] {
            let (ours, theirs) = (clamp_mesh_x_cs(fold, wave), clamp_for(fold, wave));
            the_clamp_has_root_views(&ours);
            assert_ne!(ours, theirs);
            assert!(ours.len() > theirs.len());
            assert_eq!(sfi0(&ours), sfi0(&theirs));
            let psv = |cs: &[u8]| parts(cs).part(FourCC::PSV0).unwrap().data.to_vec();
            assert_eq!(psv(&ours), psv(&theirs));
        }
        // Its word is one no other count uses, inside the words the host
        // zeroes and reads back.
        assert_eq!(CLAMP_MESH_X_AT, 15);
        assert!(!(3..CLAMP_WORDS).contains(&CLAMP_MESH_X_AT) && !(CLAMP_ZERO_AT..CLAMP_ALL_WORDS).contains(&CLAMP_MESH_X_AT));
    }

    /// The six clamps of [`clamp_wide_cs`] a rule is checked on (plain,
    /// folded, folded charging once a wave, each before and after the
    /// module's clean-up; with `mesh_x` those that also have the mesh
    /// records' rule), in the order of [`clamp_modules`]. Each with whether
    /// it folds.
    fn wide_modules(mesh_x: bool) -> Vec<(super::super::bitcode::Module, bool)> {
        let mut modules = Vec::new();
        for (fold, wave) in [(false, false), (true, false), (true, true)] {
            modules.push((clamp_shader_with(fold, wave, mesh_x, true).m, fold));
            let mut cleaned = clamp_shader_with(fold, wave, mesh_x, true).m;
            cleaned.optimise(super::super::shader_opt() & super::super::bitcode::opt::MODULE);
            modules.push((cleaned, fold));
        }
        modules
    }

    /// `VICTORY_DISPATCH_SPLIT`: every clamp of [`clamp_wide_cs`] writes a
    /// dispatch record of one row (1 in y and in z) of 65,536 to 2^20
    /// groups as asked, counts it in [`CLAMP_WIDE_AT`] and nowhere else,
    /// and charges it 64 a group. Past 2^20 groups the row is cut to
    /// 65,535 as before, and strict, past 2^22, left empty as before; a
    /// record with another count in y or z is bounded to 65,535 a
    /// dimension and 2^20 groups in all as before; a zero count beside one
    /// that is not is counted and, with [`CLAMP_WHOLE`], written wholly
    /// empty as before. Strict on and off, ahead or not, the launch
    /// guard's bit set or not, with the mesh records' rule and without.
    /// The budget still leaves the records it has no room for empty.
    #[test]
    fn one_row_dispatches_run_whole() {
        const FAR: u32 = (1 << 22) + 1;
        const MOST: u32 = CLAMP_WIDE_MOST;
        let at = CLAMP_WIDE_AT;
        // Asked; then (written, note word) not strict, and strict.
        type Rule = ([u32; 3], usize);
        let both = |written: [u32; 3], note: usize| ((written, note), (written, note));
        let cases: Vec<([u32; 3], (Rule, Rule))> = vec![
            ([0, 0, 0], both([0; 3], 0)),
            ([40, 1, 1], both([40, 1, 1], 0)),
            ([65535, 1, 1], both([65535, 1, 1], 0)),
            ([65536, 1, 1], both([65536, 1, 1], at)),
            ([67440, 1, 1], both([67440, 1, 1], at)),
            ([86544, 1, 1], both([86544, 1, 1], at)),
            ([115_200, 1, 1], both([115_200, 1, 1], at)),
            ([MOST, 1, 1], both([MOST, 1, 1], at)),
            ([MOST + 1, 1, 1], both([65535, 1, 1], 6)),
            ([1 << 22, 1, 1], both([65535, 1, 1], 6)),
            ([FAR, 1, 1], (([65535, 1, 1], 6), ([0; 3], 6))),
            ([u32::MAX, 1, 1], (([65535, 1, 1], 6), ([0; 3], 6))),
            ([70000, 2, 1], both([65535, 2, 1], 6)),
            ([70000, 1, 2], both([65535, 1, 2], 6)),
            ([70000, 16, 1], both([65535, 16, 1], 6)),
            ([70000, 17, 1], both([0; 3], 7)),
            ([1, 70000, 1], both([1, 65535, 1], 6)),
            ([1, 1, 70000], both([1, 1, 65535], 6)),
            ([7, 2, 1], both([7, 2, 1], 0)),
            ([u32::MAX; 3], (([0; 3], 7), ([0; 3], 7))),
        ];
        // A zero count beside one that is not: its counts as bounded (with
        // the launch guard's bit (0, 0, 0)) and its word, as before.
        let zeros: [([u32; 3], [u32; 3], usize); 5] = [
            ([70000, 0, 1], [65535, 0, 1], 1),
            ([70000, 1, 0], [65535, 1, 0], 1),
            ([70000, 0, 0], [65535, 0, 0], 1),
            ([0, 1, 1], [0, 1, 1], 0),
            ([0, 70000, 1], [0, 65535, 1], 0),
        ];
        let rows = cases.iter().filter(|c| c.1.0.1 == at).count() as u32;
        assert_eq!(rows, 5);
        for mesh_x in [false, true] {
            for (module, fold) in &wide_modules(mesh_x) {
                for flags in [0, CLAMP_STRICT, 2, 2 | CLAMP_STRICT, 2 | CLAMP_POOL] {
                    for whole in [0, CLAMP_WHOLE] {
                        let flags = flags | whole | CLAMP_TALLY | (31 << CLAMP_BUDGET_SHIFT);
                        let said = format!("mesh_x {mesh_x} fold {fold} flags {flags:#x}");
                        let mut asked: Vec<[u32; 3]> = cases.iter().map(|c| c.0).collect();
                        asked.extend(zeros.iter().map(|z| z.0));
                        let (out, budget) = run_records(module, *fold, 2, &asked, flags);
                        let mut want = [0u32; 64];
                        let (mut ran, mut largest) = (0, 0);
                        for ((asked, rule), got) in cases.iter().zip(&out) {
                            let (written, note) = if flags & CLAMP_STRICT != 0 { rule.1 } else { rule.0 };
                            assert_eq!(*got, written, "{said} {asked:?}");
                            // A row is run as asked or not at all.
                            assert!(note != at || *got == *asked, "{said} {asked:?}");
                            let cost = written[0] * written[1] * written[2] * 64;
                            want[note] += u32::from(note != 0);
                            want[0] += cost;
                            ran += u32::from(cost != 0);
                            largest = largest.max(cost);
                        }
                        for ((asked, kept, word), got) in zeros.iter().zip(&out[cases.len()..]) {
                            assert_eq!(*got, if whole != 0 { [0; 3] } else { *kept }, "{said} {asked:?}");
                            want[CLAMP_ZERO_AT + word] += 1;
                        }
                        // The tally: dispatches' records, largest, work.
                        (want[CLAMP_TALLY_AT + 1], want[CLAMP_TALLY_AT + 4], want[CLAMP_TALLY_AT + 7]) = (ran, largest, want[0]);
                        assert_eq!(largest, MOST * 64);
                        assert_eq!(shared_words(&budget), want[..CLAMP_ALL_WORDS], "{said}");
                        assert_eq!(budget[at], rows, "{said}");
                        assert_eq!(budget[at + 1..], [0; 64 - CLAMP_WIDE_AT - 1], "{said}");
                    }
                }
            }
            // The same records in the clamps without the rule: each row is
            // cut to 65,535 groups and counted as cut, and the word stays 0.
            for (module, fold) in &clamp_modules(mesh_x) {
                let asked = [[65536, 1, 1], [67440, 1, 1], [MOST, 1, 1], [40, 1, 1]];
                let (out, budget) = run_records(module, *fold, 2, &asked, CLAMP_WHOLE);
                assert_eq!(out, [[65535, 1, 1], [65535, 1, 1], [65535, 1, 1], [40, 1, 1]], "fold {fold}");
                assert_eq!((budget[6], budget[at], budget[0]), (3, 0, (3 * 65535 + 40) * 64), "fold {fold}");
            }
            // The budget holds: rows of 2^20 groups charge 2^26 each, so a
            // list's default budget (2^27) runs two of them and leaves the
            // others empty, counted as left empty; a mesh record of the
            // same counts is no dispatch's row.
            for (module, fold) in &wide_modules(mesh_x) {
                let (out, budget) = run_records(module, *fold, 2, &[[MOST, 1, 1]; 20], CLAMP_WHOLE);
                assert_eq!(out.iter().filter(|g| **g == [MOST, 1, 1]).count(), 2, "fold {fold}");
                assert_eq!(out.iter().filter(|g| **g == [0; 3]).count(), 18, "fold {fold}");
                assert_eq!((budget[0], budget[CLAMP_WORDS - 1], budget[at]), (1 << 27, 18, 20), "fold {fold}");
                let (out, budget) = run_records(module, *fold, 10, &[[67440, 1, 1], [MOST, 1, 1]], CLAMP_WHOLE);
                assert_eq!(out, [[65535, 1, 1]; 2], "fold {fold}");
                assert_eq!((budget[9], budget[at]), (2, 0), "fold {fold}");
                // A draw of the same words is a draw.
                let (out, budget) = run_records(module, *fold, 0, &[[67440, 1, 1]], CLAMP_WHOLE);
                assert_eq!((out, budget[0], budget[at]), (vec![[67440, 1, 1]], 67440, 0), "fold {fold}");
            }
        }
    }

    /// Words the rows' rule is tried on: many ones (a row's y and z),
    /// counts on each side of 65,535 and of 2^20, the strict bound, small
    /// counts, any 32 bits.
    fn row_word(seed: u64, at: u32) -> u32 {
        const WIDE: [u32; 16] = [
            65536, 67440, 86544, 115_200, 1 << 20, 70000, 100_000, 262_144, 65535, (1 << 20) + 1, 1 << 22, (1 << 22) + 1,
            u32::MAX, 0, 2, 16,
        ];
        let mut h = (seed ^ u64::from(at).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 29;
        match h % 16 {
            0..=7 => 1,
            8..=12 => WIDE[(h >> 8) as usize % WIDE.len()],
            13..=14 => ((h >> 8) % 3000) as u32,
            _ => (h >> 32) as u32,
        }
    }

    /// The clamps of [`clamp_wide_cs`] are the clamps they are made from
    /// (today's, and those with the mesh records' rule) but for the rows.
    /// Over records of every kind, with every flag the host sets (a
    /// count's aside), strict on and off:
    ///
    /// - a list with no dispatch record of one row of 65,536 to 2^20
    ///   groups (any draw or mesh list among them), budgets of 2^27, 2^28
    ///   and 2^31 spent to every degree: the slots and every budget word
    ///   are those of the clamp without the rule, and the new word is 0;
    /// - a list with such rows and room for all it asks (a budget of 2^31,
    ///   at most 16 records): every other record's slot is what the clamp
    ///   without the rule writes, each row's is (x, 1, 1) where that
    ///   clamp writes (65535, 1, 1); the charge and the tally's work grow
    ///   by 64 for each group no longer cut, the tally's largest is the
    ///   largest row's if larger, the rows are counted in the new word in
    ///   place of 'dispatches cut', and every other word is the same;
    /// - any list: never more charged than the budget, and each row's
    ///   slot is (x, 1, 1) or, a spent budget, (0, 0, 0).
    #[test]
    fn the_wide_clamps_are_the_clamps_but_for_those_rows() {
        let mut dice = 0x0D15_9A7Cu64;
        let mut roll = |n: u64| {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            dice % n
        };
        let (mut rows_all, mut without, mut roomy, mut emptied, mut tallied) = (0, 0, 0, 0, 0);
        for mesh_x in [false, true] {
            let (ours, theirs) = (wide_modules(mesh_x), clamp_modules(mesh_x));
            for case in 0..160u64 {
                // Even cases have room for all they ask.
                let room = case % 2 == 0;
                let records = if room { [2, 8, 16, 16][roll(4) as usize] } else { [1, 2, 31, 32, 33, 64, 65, 100, 129][roll(9) as usize] };
                let seed = case * 7919 + 3;
                let mut flags = 0;
                for bit in [2, CLAMP_POOL, CLAMP_STRICT, CLAMP_TALLY, CLAMP_WHOLE] {
                    if roll(2) == 0 {
                        flags |= bit;
                    }
                }
                let power = if room { 31 } else { [0, 28, 31][roll(3) as usize] };
                flags |= power << CLAMP_BUDGET_SHIFT;
                let full: u32 = 1 << if power == 0 { CLAMP_BUDGET_POWER } else { power };
                let spent = if room { 0 } else { [0, 0, 0, full / 2, full - (1 << 23), full - 5000, full][roll(7) as usize] };
                for ((module, fold), (reference, _)) in ours.iter().zip(&theirs) {
                    let kinds: &[Option<(u32, u32)>] = if *fold { &[None] } else { &[Some((0, 4)), Some((1, 5)), Some((2, 3)), Some((2, 4)), Some((10, 3))] };
                    for &plain in kinds {
                        let table: Vec<u32> = match plain {
                            Some((kind, words)) => (0..records).flat_map(|n| [words * n, words * n, kind, words]).collect(),
                            None => fold_case(seed, records),
                        };
                        let src = |at: u32| row_word(seed, at);
                        // The rows: where their slots are, and what they ask.
                        let rows: Vec<(usize, u32)> = table
                            .chunks(4)
                            .filter_map(|record| {
                                let [x, y, z] = [0, 1, 2].map(|k| src(record[0] + k));
                                (record[2] == 2 && y == 1 && z == 1 && x > 65535 && x <= CLAMP_WIDE_MOST).then_some((record[1] as usize, x))
                            })
                            .collect();
                        let (got, got_dst) = run_table(module, plain, &table, &src, flags, spent);
                        let (was, was_dst) = run_table(reference, plain, &table, &src, flags, spent);
                        let said = format!("mesh_x {mesh_x} case {case} fold {fold} plain {plain:?} flags {flags:#x} spent {spent}");
                        assert_eq!(was[CLAMP_WIDE_AT], 0, "{said}");
                        assert!(got[0] <= full.max(spent), "{said}");
                        assert_eq!(got[CLAMP_WIDE_AT], rows.len() as u32, "{said}");
                        for &(slot, x) in &rows {
                            let written = &got_dst[slot..slot + 3];
                            assert!(written == [x, 1, 1] || written == [0, 0, 0], "{said}: a row written {written:?}");
                        }
                        if rows.is_empty() {
                            assert_eq!(got, was, "{said}");
                            assert!(got_dst == was_dst, "{said}: slot words differ");
                            without += 1;
                        } else if room {
                            let (mut want, mut want_dst) = (was, was_dst);
                            let more: u32 = rows.iter().map(|&(_, x)| (x - 65535) * 64).sum();
                            for &(slot, x) in &rows {
                                assert_eq!(want_dst[slot..slot + 3], [65535, 1, 1], "{said}");
                                want_dst[slot] = x;
                            }
                            want[0] += more;
                            want[6] -= rows.len() as u32;
                            want[CLAMP_WIDE_AT] = rows.len() as u32;
                            if flags & CLAMP_TALLY != 0 {
                                let largest = rows.iter().map(|&(_, x)| x * 64).max().unwrap();
                                want[CLAMP_TALLY_AT + 4] = want[CLAMP_TALLY_AT + 4].max(largest);
                                want[CLAMP_TALLY_AT + 7] += more;
                                tallied += 1;
                            }
                            assert_eq!(got, want, "{said}");
                            assert!(got_dst == want_dst, "{said}: slot words differ");
                            assert_eq!(got[CLAMP_WORDS - 1], 0, "{said}");
                            roomy += 1;
                        }
                        rows_all += rows.len();
                        emptied += got[CLAMP_WORDS - 1];
                    }
                }
            }
        }
        // The cases hold many rows, lists with room for theirs (some
        // tallied), lists without a row and records a spent budget left
        // empty.
        assert!(
            rows_all > 1000 && roomy > 200 && tallied > 50 && without > 1000 && emptied > 500,
            "{rows_all} {roomy} {tallied} {without} {emptied}"
        );
    }

    /// The clamps of [`clamp_wide_cs`] are programs of their own with the
    /// clamps' bindings, group size and wave size; the clamps without the
    /// rule are other programs, as they were.
    #[test]
    fn the_wide_clamps_are_programs_of_their_own() {
        for mesh_x in [false, true] {
            for (fold, wave) in [(false, false), (true, false), (true, true)] {
                let ours = clamp_wide_cs(fold, wave, mesh_x);
                let theirs = if mesh_x { clamp_mesh_x_cs(fold, wave) } else { clamp_for(fold, wave) };
                the_clamp_has_root_views(&ours);
                assert_ne!(ours, theirs);
                assert!(ours.len() > theirs.len());
                assert_eq!(sfi0(&ours), sfi0(&theirs));
                let psv = |cs: &[u8]| parts(cs).part(FourCC::PSV0).unwrap().data.to_vec();
                assert_eq!(psv(&ours), psv(&theirs));
            }
            assert_ne!(clamp_wide_cs(false, false, mesh_x), clamp_wide_cs(false, false, !mesh_x));
        }
        // Its word is the first past those every clamp writes, inside the
        // budget buffer; its bound is the clamps' bound of a dispatch's
        // groups in all, under the strict rule's 2^22.
        assert_eq!((CLAMP_WIDE_AT, CLAMP_ALL_WORDS), (31, 31));
        assert_eq!(CLAMP_WIDE_MOST, 1 << 20);
        assert!(CLAMP_WIDE_NOTE.contains("run whole"));
    }

    fn the_clamp_has_root_views(cs: &[u8]) {
        assert_eq!(program(cs), [0x66, 0, 5, 0]);
        let psv = parts(cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 36..4 + 40], [64, 0, 0, 0]);
        let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
        let registers: Vec<(u32, u32)> = (0..count)
            .map(|n| {
                let at = 60 + 24 * n;
                let word = |k: usize| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                (word(0), word(2))
            })
            .collect();
        assert_eq!(registers, [(2, 0), (4, 1), (4, 2), (7, 3), (7, 4)]);
    }

    /// The ambient pass, in its four forms: 8x8 threads, the root
    /// constants its only binding (both views from the heap), one store
    /// to the light image; only the forms that follow the sky read it, and
    /// only those that hold read the light first.
    #[test]
    fn the_ambient_pass_is_a_compute_shader_reading_the_heap() {
        for sky in [false, true] {
            for hold in [false, true] {
                let cs = ambient_cs(sky, hold);
                assert_eq!(program(&cs), [0x66, 0, 5, 0], "{sky} {hold}");
                let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
                assert_eq!(psv[4 + 36..4 + 48], [8, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0]);
                let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
                assert_eq!(count, 1);
                let word = |k: usize| u32::from_le_bytes(psv[60 + 4 * k..64 + 4 * k].try_into().unwrap());
                assert_eq!([word(0), word(1), word(2), word(3)], [2, super::super::USER_DATA_SPACE, 0, 0]);
                // Heap-indexed views (`ResourceDescriptorHeap`).
                let sfi0 = parts(&cs).part(FourCC::SFI0).unwrap().data;
                assert_ne!(u64::from_le_bytes(sfi0.try_into().unwrap()) & 0x200_0000, 0);
            }
        }
        // The forms differ: the sky's 64 loads, the hold's load and second
        // packing make them longer.
        let size = |sky, hold| ambient_cs(sky, hold).len();
        assert!(size(true, false) > size(false, false));
        assert!(size(false, true) > size(false, false));
    }

    /// The sampler pass's shader: a compute shader of one thread whose one
    /// binding is the sampler `s0` (a comparison sampler in the second
    /// form), which it samples with; the views come from the heap.
    #[test]
    fn the_sampler_pass_samples_through_its_one_sampler() {
        for comparison in [false, true] {
            let cs = sampler_place_cs(comparison);
            assert_eq!(program(&cs), [0x66, 0, 5, 0], "{comparison}");
            let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
            assert_eq!(psv[4 + 36..4 + 48], [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
            let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
            assert_eq!(count, 1);
            let word = |k: usize| u32::from_le_bytes(psv[60 + 4 * k..64 + 4 * k].try_into().unwrap());
            assert_eq!([word(0), word(1), word(2), word(3)], [1, super::super::SAMPLER_SPACE, 0, 0]);
            let sfi0 = parts(&cs).part(FourCC::SFI0).unwrap().data;
            assert_ne!(u64::from_le_bytes(sfi0.try_into().unwrap()) & 0x200_0000, 0);
        }
        // The sample itself, by form, and the sampler's kind.
        let mut s = Shader::new(false);
        s.cmp_samplers = 1;
        s.samplers = 1;
        let b = s.entry;
        s.sampler_handle(b, 0);
        assert_eq!(s.annotations, [(14 | 0x8000, 0)]);
        assert_ne!(sampler_place_cs(false), sampler_place_cs(true));
        assert_eq!(sampler_place_cs(true), sampler_place_cs(true), "the same bytes every time");
    }

    /// The bounce passes: compute shaders of 16x9 and 8x8 threads whose
    /// bindings are the root constants and the root UAV of regions, the
    /// images coming from the heap; only the gather uses group shared
    /// memory.
    #[test]
    fn the_bounce_passes_are_compute_shaders_with_a_root_uav() {
        let space = super::super::ROOT_CBV_SPACE;
        for (cs, threads) in [
            (ambient_gi_gather_cs(), [16u8, 9, 1]),
            (ambient_gi_gather_follow_cs(), [16, 9, 1]),
            (ambient_gi_apply_cs(), [8, 8, 1]),
        ] {
            assert_eq!(program(&cs), [0x66, 0, 5, 0]);
            let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
            let want: Vec<u8> = threads.iter().flat_map(|&t| [t, 0, 0, 0]).collect();
            assert_eq!(psv[4 + 36..4 + 48], want[..]);
            let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
            let bindings: Vec<[u32; 5]> = (0..count)
                .map(|n| {
                    let at = 60 + 24 * n;
                    std::array::from_fn(|k| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap()))
                })
                .collect();
            assert_eq!(bindings, [[2, super::super::USER_DATA_SPACE, 0, 0, 13], [7, space, 1, 1, 11]]);
            let sfi0 = parts(&cs).part(FourCC::SFI0).unwrap().data;
            assert_ne!(u64::from_le_bytes(sfi0.try_into().unwrap()) & 0x200_0000, 0);
        }
        assert_eq!(u32::from(GI_REGIONS), 1);
    }

    /// A history image of one colour everywhere.
    fn flat(c: [f32; 3]) -> impl Fn(u32, u32) -> [f32; 3] {
        move |_, _| c
    }

    fn level(v: [f32; 3]) -> f32 {
        v[0] * AMBIENT_LUMA[0] + v[1] * AMBIENT_LUMA[1] + v[2] * AMBIENT_LUMA[2]
    }

    const COLOUR: [f32; 3] = [0.6, 0.588, 0.564];

    /// Every region and every texel of a grey history, at any level, get
    /// the constant light (to float rounding).
    #[test]
    fn a_grey_history_gives_the_constant_light() {
        for grey in [1e-4, 0.05, 0.18, 1.0, 37.0, 60000.0] {
            let regions = gi_regions(flat([grey; 3]), 240, 135, COLOUR);
            assert_eq!(regions.len(), 144);
            for r in &regions {
                assert_eq!(r, &regions[0], "{grey}");
                for n in 0..3 {
                    assert!((r[n] - COLOUR[n]).abs() <= COLOUR[n] * 1e-5, "{grey}: {r:?}");
                }
            }
            for (x, y) in [(0, 0), (959, 539), (480, 270), (17, 501), (959, 0)] {
                assert_eq!(gi_texel(&regions, x, y, 960, 540), regions[0], "{grey} at {x},{y}");
            }
        }
    }

    /// A warm orange room: a warm light (red over blue well above the
    /// constant's), whose mean level stays the constant's.
    #[test]
    fn a_warm_room_gives_a_warm_light() {
        let regions = gi_regions(flat([1.0, 0.45, 0.2]), 320, 180, COLOUR);
        let warm = COLOUR[0] / COLOUR[2];
        for r in &regions {
            assert!(r[0] / r[2] > 2.0 * warm, "{r:?}");
            assert!(r[0] > COLOUR[0] && r[2] < COLOUR[2], "{r:?}");
            assert!((level(*r) / level(COLOUR) - 1.0).abs() < 0.02, "{r:?}");
        }
        // A cold room the other way.
        let regions = gi_regions(flat([0.2, 0.3, 0.9]), 320, 180, COLOUR);
        assert!(regions.iter().all(|r| r[0] < r[2]));
    }

    /// A black history (or one of NaN) gives the constant; black regions
    /// beside lit ones keep the floor; nothing, not even the sun or an
    /// infinity, goes past the cap.
    #[test]
    fn the_light_stays_between_the_floor_and_the_cap() {
        assert_eq!(gi_regions(flat([0.0; 3]), 240, 135, COLOUR), vec![COLOUR; 144]);
        assert_eq!(gi_regions(flat([f32::NAN; 3]), 240, 135, COLOUR), vec![COLOUR; 144]);
        assert_eq!(gi_regions(flat([-1.0; 3]), 240, 135, COLOUR), vec![COLOUR; 144]);
        // Left half black, right half lit; a sun in one corner; an infinity.
        let scene = |x: u32, y: u32| {
            if x < 120 {
                [0.0; 3]
            } else if x > 230 && y < 10 {
                [50000.0, 48000.0, 40000.0]
            } else if (x, y) == (199, 98) {
                [f32::INFINITY, 0.0, f32::NAN]
            } else {
                [0.4, 0.3, 0.2]
            }
        };
        let regions = gi_regions(scene, 240, 135, COLOUR);
        for (n, r) in regions.iter().enumerate() {
            for ch in 0..3 {
                assert!(r[ch].is_finite(), "{n}: {r:?}");
                assert!(r[ch] >= COLOUR[ch] * GI_FLOOR * (1.0 - 1e-6), "{n}: {r:?}");
                assert!(r[ch] <= COLOUR[ch] * GI_CAP * (1.0 + 1e-6), "{n}: {r:?}");
            }
        }
        // The black half is at the floor, the sun's region at the cap.
        assert_eq!(regions[0], COLOUR.map(|c| c * GI_FLOOR));
        assert_eq!(regions[15], COLOUR.map(|c| c * GI_CAP));
        for x in (0..960).step_by(37) {
            for y in (0..540).step_by(29) {
                let t = gi_texel(&regions, x, y, 960, 540);
                for ch in 0..3 {
                    assert!(t[ch] >= COLOUR[ch] * GI_FLOOR * (1.0 - 1e-6) && t[ch] <= COLOUR[ch] * GI_CAP * (1.0 + 1e-6));
                }
            }
        }
    }

    /// Windows, lamps or a sky far brighter than the room do not dim it:
    /// the rest of the frame keeps the constant light, the bright regions
    /// get the cap and black bars the floor (over the mean of all regions,
    /// ten windows 25 times the room put it at 0.78 of the constant, and a
    /// sky over a third of the screen at the floor).
    #[test]
    fn bright_windows_or_a_sky_leave_the_rest_at_the_constant() {
        let room = 0.3f32;
        let near = |a: [f32; 3]| (0..3).all(|n| (a[n] - COLOUR[n]).abs() <= COLOUR[n] * 1e-5);
        let windows = |cx: u32, cy: u32| cy == 1 && (3..13).contains(&cx);
        let lamps = |cx: u32, cy: u32| cy == 2 && cx < 14;
        let sky = |_: u32, cy: u32| cy < 3;
        // Letterbox bars, one region more at the bottom: 127 lit regions.
        let bars = |cx: u32, cy: u32| cy == 0 || cy == 8 && cx == 0;
        let none = |_: u32, _: u32| false;
        let cases: [(&dyn Fn(u32, u32) -> bool, f32, &dyn Fn(u32, u32) -> bool); 5] = [
            (&windows, 25.0, &none),
            (&lamps, 100.0, &none),
            (&sky, 100.0, &none),
            (&windows, 25.0, &bars),
            (&none, 1.0, &bars),
        ];
        for (case, (bright, times, black)) in cases.into_iter().enumerate() {
            // A history of 240x135: region (x / 15, y / 15).
            let history = |x: u32, y: u32| {
                let (cx, cy) = (x / 15, y / 15);
                if black(cx, cy) {
                    [0.0; 3]
                } else if bright(cx, cy) {
                    [room * times; 3]
                } else {
                    [room; 3]
                }
            };
            let regions = gi_regions(history, 240, 135, COLOUR);
            let mut sum = 0.0;
            for (n, &r) in regions.iter().enumerate() {
                let (cx, cy) = (n as u32 % 16, n as u32 / 16);
                if black(cx, cy) {
                    assert_eq!(r, COLOUR.map(|c| c * GI_FLOOR), "{case}: {n}");
                } else if bright(cx, cy) {
                    assert_eq!(r, COLOUR.map(|c| c * GI_CAP), "{case}: {n}");
                } else {
                    assert!(near(r), "{case}: {n} {r:?}");
                }
                sum += level(r);
            }
            let mean = sum / 144.0 / level(COLOUR);
            assert!(mean > 0.85 && mean < 1.17, "{case}: {mean}");
        }
    }

    /// The gather's median, a place for each region among the lit ones
    /// (ties broken by place) and the two middle places' levels, is the
    /// sorted median of the lit levels, for odd and even counts, ties and
    /// unlit regions.
    #[test]
    fn the_median_by_places_is_the_sorted_median() {
        let mut seed = 0x9e37_79b9u32;
        for case in 0..400 {
            let levels: Vec<f32> = (0..144)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    match seed >> 28 {
                        0..=2 => 0.0,
                        3 => 1e-7,
                        4..=7 => (seed >> 24 & 3) as f32 * 0.25,
                        _ => (seed >> 8) as f32 * 1e-6,
                    }
                })
                .map(|l| if case % 50 == 0 { 0.0 } else { l })
                .collect();
            let lit = levels.iter().filter(|&&l| l > GI_LEAST).count() as u32;
            let mut halves = [None; 2];
            for (at, &mine) in levels.iter().enumerate() {
                let mut rank = 0;
                for (n, &v) in levels.iter().enumerate() {
                    rank += u32::from(v > GI_LEAST && (v < mine || v == mine && n < at));
                }
                for (half, place) in [lit.wrapping_sub(1) >> 1, lit >> 1].into_iter().enumerate() {
                    if mine > GI_LEAST && rank == place {
                        assert!(halves[half].is_none(), "{case}");
                        halves[half] = Some(mine);
                    }
                }
            }
            let mut sorted: Vec<f32> = levels.iter().copied().filter(|&l| l > GI_LEAST).collect();
            sorted.sort_by(f32::total_cmp);
            if sorted.is_empty() {
                assert_eq!(halves, [None; 2], "{case}");
            } else {
                let want = [sorted[(sorted.len() - 1) / 2], sorted[sorted.len() / 2]];
                assert_eq!(halves, want.map(Some), "{case}");
            }
        }
    }

    /// Fed back on itself (the history is the room's colour lit by the
    /// last estimate alone, the worst case), the light settles in a few
    /// frames to one bounce of the room's colour under the tint, not its
    /// powers.
    #[test]
    fn the_estimate_lit_by_itself_settles_to_one_bounce() {
        let room = [0.8f32, 0.5, 0.3];
        let mut light = vec![COLOUR; 144];
        let mut last = light.clone();
        for frame in 0..24 {
            let lit = light.clone();
            // Each region's history is the room's colour times its light.
            let history = move |x: u32, y: u32| {
                let cell = (y * 9 / 180 * 16 + x * 16 / 320) as usize;
                std::array::from_fn(|n| room[n] * lit[cell][n])
            };
            last = light;
            light = gi_regions(history, 320, 180, COLOUR);
            assert!(light.iter().all(|r| r.iter().all(|v| v.is_finite())), "frame {frame}");
        }
        for (a, b) in light.iter().zip(&last) {
            for n in 0..3 {
                assert!((a[n] - b[n]).abs() < 1e-4, "{a:?} {b:?}");
            }
        }
        // One bounce: the light's colour over the constant's is the room's
        // under the tint (what lit the room).
        let r = light[0];
        let ratio = (r[0] / COLOUR[0]) / (r[2] / COLOUR[2]);
        let bounce = (room[0] * COLOUR[0]) / (room[2] * COLOUR[2]);
        assert!((ratio / bounce - 1.0).abs() < 0.02, "{r:?} {ratio} {bounce}");
        assert!((level(r) / level(COLOUR) - 1.0).abs() < 0.03, "{r:?}");
    }

    /// Without `VICTORY_AMBIENT_GI_FOLLOW` the gather is the pass it was
    /// before the rule, byte for byte (its length and FNV-1a, taken at
    /// e7a0e65b); the follow form is another program, the same every time.
    #[test]
    fn the_plain_gather_is_as_before_the_follow_rule() {
        let fnv = |bytes: &[u8]| bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        let plain = ambient_gi_gather_cs();
        assert_eq!((plain.len(), fnv(&plain)), (22112, 0x3c39_838f_d550_bc85));
        let follow = ambient_gi_gather_follow_cs();
        assert_ne!(plain, follow);
        assert_eq!(follow, ambient_gi_gather_follow_cs());
        assert_eq!(GI_NEAR.iter().flatten().sum::<u32>(), 16);
        assert_eq!(GI_LDS_FOLLOW, 290 + 432);
    }

    /// A picture no brighter than the room the constant was chosen for
    /// keeps the light it had, region for region; a picture of one bright
    /// colour is lit by it up to the most, at the screen's edges and
    /// corners as in the middle.
    #[test]
    fn a_dim_room_keeps_its_light_and_a_bright_picture_is_held() {
        for room in [[0.0f32; 3], [0.05, 0.04, 0.03], [0.3; 3], [1.1, 0.9, 0.2]] {
            assert_eq!(gi_regions_follow(flat(room), 240, 135, COLOUR, 0.5, 8.0), gi_regions(flat(room), 240, 135, COLOUR), "{room:?}");
        }
        assert_eq!(gi_regions_follow(flat([f32::NAN; 3]), 240, 135, COLOUR, 0.5, 8.0), vec![COLOUR; 144]);
        // Half of 4 is 2 everywhere: above the constant, below the most.
        assert_eq!(gi_regions_follow(flat([4.0; 3]), 240, 135, COLOUR, 0.5, 8.0), vec![[2.0; 3]; 144]);
        for bright in [[10.0f32; 3], [f32::INFINITY; 3], [50000.0, 48000.0, 40000.0]] {
            assert_eq!(gi_regions_follow(flat(bright), 240, 135, COLOUR, 0.5, 8.0), vec![COLOUR.map(|c| 8.0 * c); 144], "{bright:?}");
        }
    }

    /// The diner's view of the shop front: a sunlit wall over a shaded
    /// front, behind a dark window frame. The plain estimate leaves the
    /// shade within half as much again of the constant; with the rule the
    /// shade takes the sunlit wall's light, in its colour, no region gets
    /// less than it had, and none more than the most.
    #[test]
    fn the_shade_beside_a_sunlit_wall_is_lit_by_the_wall() {
        let sun = [16.4f32, 13.8, 9.1];
        // 240x135: region (x / 15, y / 15). The wall: rows 1-2 and 5; the
        // shaded front: rows 3-4, columns 8-12; the diner around: dark.
        let scene = |x: u32, y: u32| {
            let (cx, cy) = (x / 15, y / 15);
            if !(6..14).contains(&cx) {
                [0.02, 0.02, 0.03]
            } else if cy == 1 || cy == 2 || cy == 5 {
                sun
            } else if (3..5).contains(&cy) && (8..13).contains(&cx) {
                [0.24, 0.28, 0.38]
            } else {
                [0.3; 3]
            }
        };
        let plain = gi_regions(scene, 240, 135, COLOUR);
        let follow = gi_regions_follow(scene, 240, 135, COLOUR, 0.5, 8.0);
        for (n, (a, b)) in plain.iter().zip(&follow).enumerate() {
            for ch in 0..3 {
                assert!(b[ch] >= a[ch] && b[ch] <= 8.0 * COLOUR[ch] && b[ch].is_finite(), "{n}: {a:?} {b:?}");
            }
        }
        // The shaded front's regions under the wall (row 3) and over the
        // lower wall (row 4): the plain light at most the cap; the rule's
        // the wall's share of what is near, half of it (more than twice
        // the plain light), warm as the wall.
        for at in [16 * 3 + 10, 16 * 4 + 10] {
            assert!(level(plain[at]) <= GI_CAP * level(COLOUR) * 1.000_001, "{:?}", plain[at]);
            // Near it: a row of the wall (4 of 16 parts) and the shade.
            let near: [f32; 3] = std::array::from_fn(|ch| (4.0 * sun[ch] + 12.0 * [0.24, 0.28, 0.38][ch]) / 16.0);
            for ch in 0..3 {
                assert!((follow[at][ch] / (0.5 * near[ch]) - 1.0).abs() < 1e-5, "{at}: {:?}", follow[at]);
            }
            assert!(level(follow[at]) > 2.0 * level(plain[at]), "{:?} {:?}", follow[at], plain[at]);
            assert!(follow[at][0] / follow[at][2] > 1.5);
        }
        // Far from the wall, in the dark diner, nothing changes.
        assert_eq!(follow[16 * 4 + 1], plain[16 * 4 + 1]);
        assert_eq!(follow[16 * 8 + 15], plain[16 * 8 + 15]);
    }

    /// Fed back on itself (each frame's history is the surfaces' colour
    /// times the light they got, the sun's on one wall added), the light
    /// settles: to less than the sum of every bounce at the gain, never
    /// past the most, even with a gain and surfaces that would grow it
    /// without end.
    #[test]
    fn the_follow_light_fed_back_settles_under_the_most() {
        let surface = [0.7f32, 0.6, 0.45];
        for (gain, grows) in [(0.5f32, false), (2.0, true)] {
            let mut light = vec![COLOUR; 144];
            let mut last = light.clone();
            for _ in 0..200 {
                let lit = light.clone();
                let history = move |x: u32, y: u32| {
                    let (cx, cy) = (x * 16 / 320, y * 9 / 180);
                    let direct = if cy < 3 && cx > 9 { 20.0 } else { 0.0 };
                    std::array::from_fn(|n| surface[n] * (direct + lit[(cy * 16 + cx) as usize][n]))
                };
                last = light;
                light = gi_regions_follow(history, 320, 180, COLOUR, gain, 8.0);
            }
            for (a, b) in light.iter().zip(&last) {
                for n in 0..3 {
                    assert!(a[n].is_finite() && a[n] <= 8.0 * COLOUR[n] && (a[n] - b[n]).abs() <= 1e-3 * a[n], "{gain}: {a:?} {b:?}");
                }
            }
            // The sunlit corner's light: the most where the gain would
            // grow it; else under every bounce of the wall's own light.
            let corner = light[15];
            if grows {
                assert_eq!(corner, COLOUR.map(|c| 8.0 * c));
            } else {
                for n in 0..3 {
                    let every = gain * surface[n] * 20.0 / (1.0 - gain * surface[n]);
                    assert!(corner[n] > COLOUR[n] * GI_CAP && corner[n] <= every * 1.001, "{corner:?} {every}");
                }
            }
        }
    }

    /// The texels take a region's light at its centre and blend smoothly
    /// to the next, held at the edges; the points stay inside the image.
    #[test]
    fn texels_blend_between_region_centres() {
        let mut regions = vec![[1.0f32; 3]; 144];
        regions[16 * 4 + 7] = [2.0; 3];
        // A centre of region (7, 4) in 1600x900: (750, 450) is 7.5/16 and
        // 4.5/9 of the way, so the texel whose middle is there.
        let at = |x, y| gi_texel(&regions, x, y, 1600, 900)[0];
        assert!((at(749, 449) - 2.0).abs() < 0.02 && at(749, 449) <= 2.0);
        assert!(at(700, 449) > 1.0 && at(700, 449) < at(740, 449));
        assert_eq!(at(0, 0), 1.0);
        assert_eq!(at(1599, 899), 1.0);
        for (size, cells) in [(240, 16), (135, 9), (320, 16), (180, 9), (16, 16), (9, 9), (1, 16), (7, 9)] {
            for cell in 0..cells {
                for n in 0..GI_POINTS {
                    assert!(gi_point(cell, n, size, cells) < size, "{size} {cells} {cell} {n}");
                }
            }
        }
        assert_eq!(gi_point(0, 0, 240, 16), 0);
        assert_eq!(gi_point(15, 7, 240, 16), 239);
    }

    #[test]
    fn the_census_classes_of_grid_entries() {
        // ph6's entries at the phone: probe ids 0-65, no room bits.
        assert_eq!(census_class(0x0000_0041), Some(0));
        // A room the title set, or exterior: a room.
        assert_eq!(census_class(0x62 << 17 | 7), Some(1));
        assert_eq!(census_class(1 << 31 | 5), Some(1));
        // Bit 30 (kept by the geometry check) is no room.
        assert_eq!(census_class(1 << 30 | 3), Some(0));
        // No entry, or inside geometry: not counted.
        assert_eq!(census_class(u32::MAX), None);
        assert_eq!(census_class(1 << 29 | 3), None);
    }

    #[test]
    fn the_floor_count_covers_every_record() {
        // ph6's arrays: 1,024 and 2,688 bytes of records, 6,144 of outputs.
        assert_eq!(floor_groups(1024, 6144), 1);
        assert_eq!(floor_groups(2688, 6144), 1);
        // 96 records (3 groups of the mixer's 32): two groups of ours.
        assert_eq!(floor_groups(96 * 128, 6144), 2);
        // The fewer of the two arrays, at least one group, at most the cap.
        assert_eq!(floor_groups(96 * 128, 16 * 16), 1);
        assert_eq!(floor_groups(0, 0), 1);
        assert_eq!(floor_groups(u64::MAX, u64::MAX), FLOOR_GROUPS);
    }

    #[test]
    fn the_phones_record_at_the_floor_counts() {
        // ph6: base 2750, flags 0x320, output w 0.55 = 2750 x 0.0002.
        assert!(at_floor(0x320, 2750.0, 0.55, 0.0002));
        assert!(!at_floor(0x320, 2750.0, 250.0, 0.0002));
        // Not adaptive (bit 8 clear: record 0, flags 0x86), or unlit.
        assert!(!at_floor(0x86, 2750.0, 0.55, 0.0002));
        assert!(!at_floor(0x320, 0.0, 0.0, 0.0002));
    }

    /// The census's and the floor count's bindings, as their host root
    /// signatures declare them.
    #[test]
    fn the_cache_passes_bind_their_root_views() {
        for grid_uav in [false, true] {
            let cs = cache_census_cs(grid_uav);
            let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
            assert_eq!(psv[4 + 36..4 + 48], [64, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
            let kinds: Vec<u32> = psv_bindings(&cs).iter().map(|b| b.0).collect();
            // A constant buffer, the grid (raw SRV 4 or raw UAV 7), the
            // counters' UAV.
            assert_eq!(kinds, if grid_uav { vec![2, 7, 7] } else { vec![2, 4, 7] }, "{grid_uav}");
        }
        for form in 0..8u8 {
            let cs = mixer_floor_cs(form);
            let kinds: Vec<u32> = psv_bindings(&cs).iter().map(|b| b.0).collect();
            assert_eq!(kinds.len(), 5, "{form}");
            let uavs = kinds.iter().filter(|&&k| k == 7).count();
            assert_eq!(uavs, 1 + form.count_ones() as usize, "{form}");
        }
    }

    /// The card indices pass: 64 threads, its constants, the raw SRV of the
    /// title's indices and the raw UAVs of the checked indices and the
    /// counters at their root parameters' registers; three loads and the
    /// store in the triangle's block, the count's add in a block of its own.
    #[test]
    fn the_card_indices_pass_is_a_compute_shader_with_root_views() {
        let cs = rt_indices_cs();
        assert_eq!(program(&cs), [0x66, 0, 5, 0]);
        let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 36..4 + 48], [64, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        let kinds: Vec<(u32, u32)> = psv_bindings(&cs).iter().map(|b| (b.0, b.1)).collect();
        let [from, out, counts] = [RT_INDICES_FROM, RT_INDICES_OUT, RT_INDICES_COUNTS].map(u32::from);
        assert_eq!(kinds, [(2, 0), (4, from), (7, out), (7, counts)]);
        assert_eq!(cs, rt_indices_cs(), "the same bytes every time");
        let s = rt_indices_shader();
        let blocks = |name: &str| -> Vec<usize> {
            s.ops.iter().zip(&s.op_blocks).filter(|(op, _)| *op == name).map(|(_, &b)| b).collect()
        };
        let loads = blocks("rawBufferLoad.i32");
        assert_eq!(loads.len(), 3);
        assert!(loads.iter().all(|&b| b == loads[0]) && loads[0] != s.entry);
        assert_eq!(blocks("rawBufferStore.i32"), [loads[0]]);
        let add = blocks("atomicBinOp.i32");
        assert_eq!(add.len(), 1);
        assert!(add[0] != loads[0] && add[0] != s.entry);
    }

    /// The pass's indices: 16-bit ones from either half of a word (the
    /// first 2 bytes past a boundary), 32-bit ones as they are, and a
    /// triangle with an index at or past the vertex count made three 0s and
    /// counted; the span read ends at the next 4-byte boundary.
    #[test]
    fn the_card_indices_are_checked_against_the_vertex_count() {
        let narrow: Vec<u8> = [0xeeee_u16, 0, 1, 2, 2, 1, 3, 4, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(rt_indices(&narrow, 2, false, 3, 4), (vec![0, 1, 2, 2, 1, 3, 0, 0, 0], 1));
        assert_eq!(rt_indices(&narrow, 2, false, 3, 5), (vec![0, 1, 2, 2, 1, 3, 4, 0, 1], 0));
        assert_eq!(rt_indices(&narrow[2..], 0, false, 2, 4), (vec![0, 1, 2, 2, 1, 3], 0));
        let wide: Vec<u8> = [7_u32, 8, 9, 0x1_0000, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(rt_indices(&wide, 0, true, 2, 10), (vec![7, 8, 9, 0, 0, 0], 1));
        assert_eq!(rt_indices(&wide, 0, true, 2, 0x1_0001), (vec![7, 8, 9, 0x1_0000, 0, 1], 0));
        // 9 indices of 2 bytes 2 bytes in: 20 bytes; 6 at the boundary: 12.
        assert_eq!(rt_indices_span(2, 9, 2), 20);
        assert_eq!(rt_indices_span(0, 6, 2), 12);
        assert_eq!(rt_indices_span(0, 6, 4), 24);
        assert_eq!(rt_indices_span(2, 3, 2), 8);
        assert_eq!(narrow.len() as u64, rt_indices_span(2, 9, 2));
    }

    /// The volume cap's shader: a compute shader of 4x4x4 threads whose
    /// bindings are the root constants and the root UAV of counters, the
    /// volume coming from the heap; it declares wave operations and typed
    /// loads from a UAV of several channels.
    #[test]
    fn the_volume_cap_is_a_compute_shader_with_a_root_uav() {
        let cs = volume_cap_cs();
        assert_eq!(program(&cs), [0x66, 0, 5, 0]);
        let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
        assert_eq!(psv[4 + 36..4 + 48], [4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0]);
        let kinds: Vec<(u32, u32)> = psv_bindings(&cs).iter().map(|b| (b.0, b.1)).collect();
        // The constants, then the counters' raw UAV at its root parameter's
        // register.
        assert_eq!(kinds, [(2, 0), (7, u32::from(VOLUME_CAP_COUNTS))]);
        let features = sfi0(&cs);
        for (bit, what) in [(0x200_0000, "heap views"), (0x800, "typed UAV loads"), (0x4000, "wave operations")] {
            assert_ne!(features & bit, 0, "{what}");
        }
        assert_eq!(cs, volume_cap_cs(), "the same bytes every time");
    }

    /// The operations the volume cap's code holds, by where they run: one
    /// load, the two wave sums and the first-lane test before any branch
    /// (every thread of a wave reaches them), one store in a branch of its
    /// own, the two atomic adds in another.
    #[test]
    fn the_volume_cap_stores_only_in_its_branch() {
        let s = volume_cap_shader();
        let blocks = |name: &str| -> Vec<usize> {
            s.ops.iter().zip(&s.op_blocks).filter(|(op, _)| *op == name).map(|(_, &b)| b).collect()
        };
        let entry = s.entry;
        assert_eq!(blocks("textureLoad.f32"), [entry]);
        assert_eq!(blocks("waveActiveOp.i32"), [entry; VOLUME_CAP_COUNTED.len()]);
        assert_eq!(blocks("waveIsFirstLane"), [entry]);
        assert_eq!(blocks("createHandleFromHeap"), [entry]);
        let store = blocks("textureStore.f32");
        assert_eq!(store.len(), 1);
        assert_ne!(store[0], entry);
        let adds = blocks("atomicBinOp.i32");
        assert_eq!(adds.len(), VOLUME_CAP_COUNTED.len());
        assert!(adds.iter().all(|&b| b == adds[0]) && adds[0] != entry && adds[0] != store[0], "{adds:?}");
        // No float min or max (their NaN case is the driver's to fold), no
        // other access.
        for none in ["binary.f32", "unary.f32", "rawBufferLoad.i32", "rawBufferStore.i32", "textureLoad.i32", "textureStore.i32"] {
            assert!(blocks(none).is_empty(), "{none}");
        }
    }

    /// The cap on one texel: at or under it nothing is written, over it
    /// the same hue at the cap's level.
    #[test]
    fn a_texel_over_the_cap_keeps_its_hue_at_the_cap() {
        let level = |c: [f32; 3]| c[0] * AMBIENT_LUMA[0] + c[1] * AMBIENT_LUMA[1] + c[2] * AMBIENT_LUMA[2];
        assert_eq!(volume_capped([0.0; 3], 0.9), Capped::Kept);
        assert_eq!(volume_capped([0.5, 0.5, 0.5], 0.9), Capped::Kept);
        // Exactly at the cap: kept (only what is over is written).
        let at = [1.0, 1.0, 1.0];
        assert_eq!(volume_capped(at, level(at)), Capped::Kept);
        // A sky-blue cell 20 times over: a twentieth of each channel, and
        // far over.
        let sky = [8.0, 14.0, 30.0];
        let cap = level(sky) / 20.0;
        let Capped::Held { to: held, far } = volume_capped(sky, cap) else { panic!("held") };
        assert!(far);
        assert!((level(held) - cap).abs() <= cap * 1e-5, "{held:?}");
        for n in 0..3 {
            assert!((held[n] / sky[n] - 0.05).abs() < 1e-6, "{held:?}");
        }
        // A lamp's own shaft just over the cap loses only the excess, and
        // is not far over.
        let Capped::Held { to: shaft, far } = volume_capped([1.0, 0.9, 0.7], 0.8) else { panic!("held") };
        assert!(!far);
        assert!(shaft[0] > 0.85 && shaft[0] < 1.0, "{shaft:?}");
        // Far over starts past eight times the cap.
        let grey = |v: f32| volume_capped([v; 3], 1.0);
        assert!(matches!(grey(7.9), Capped::Held { far: false, .. }));
        assert!(matches!(grey(8.1), Capped::Held { far: true, .. }));
    }

    /// What is not a number: an infinity counts as the largest value the
    /// format holds and is held like it (never infinity times nothing); a
    /// NaN is left, and said.
    #[test]
    fn the_volume_cap_makes_no_nan_and_decides_none() {
        let cap = 0.9;
        let Capped::Held { to: held, far } = volume_capped([f32::INFINITY, 1.0, 0.0], cap) else { panic!("held") };
        assert!(far && held.iter().all(|v| v.is_finite() && *v >= 0.0), "{held:?}");
        assert_eq!(Capped::Held { to: held, far }, volume_capped([VOLUME_CAP_MOST, 1.0, 0.0], cap));
        let Capped::Held { to: white, .. } = volume_capped([f32::INFINITY; 3], cap) else { panic!("held") };
        assert!(white.iter().all(|v| (v - cap).abs() < 1e-4), "{white:?}");
        for nan in [[f32::NAN, 0.0, 0.0], [0.0, f32::NAN, 5.0], [f32::INFINITY, 1.0, f32::NAN]] {
            assert_eq!(volume_capped(nan, cap), Capped::NotANumber, "{nan:?}");
        }
        // A NaN of any payload and either sign, by its bits.
        for bits in [0x7f80_0001u32, 0x7fc0_0000, 0xffc0_0000, 0x7fff_ffff] {
            assert_eq!(volume_capped([0.0, f32::from_bits(bits), 0.0], cap), Capped::NotANumber, "{bits:#x}");
        }
        // The largest values R11G11B10 holds are numbers: held, not told
        // for an infinity's bits.
        let Capped::Held { to: most, .. } = volume_capped([65024.0, 65024.0, 64512.0], cap) else { panic!("held") };
        assert!(most.iter().all(|v| v.is_finite()), "{most:?}");
    }

    /// dxil-spirv (vkd3d-proton's translator) takes each shader and its
    /// SPIR-V validates, when `VICTORY_DXIL_SPIRV` names its command-line
    /// tool; else skipped.
    #[test]
    fn dxil_spirv_takes_our_shaders() {
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("victory-ours-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root_views = [
            "--root-descriptor", "srv", "1", "1", "--root-descriptor", "uav", "1", "2",
            "--root-descriptor", "uav", "1", "3",
        ];
        let clamp_views = [
            "--root-descriptor", "srv", "1", "1", "--root-descriptor", "srv", "1", "2",
            "--root-descriptor", "uav", "1", "3", "--root-descriptor", "uav", "1", "4",
        ];
        let gi_views = ["--root-descriptor", "uav", "1", "1"];
        let census_views = ["--root-descriptor", "srv", "1", "1", "--root-descriptor", "uav", "1", "2"];
        let census_uav_views = ["--root-descriptor", "uav", "1", "1", "--root-descriptor", "uav", "1", "2"];
        let floor_srv_views = [
            "--root-descriptor", "srv", "1", "1", "--root-descriptor", "srv", "1", "2",
            "--root-descriptor", "srv", "1", "3", "--root-descriptor", "uav", "1", "4",
        ];
        let floor_uav_views = [
            "--root-descriptor", "uav", "1", "1", "--root-descriptor", "uav", "1", "2",
            "--root-descriptor", "uav", "1", "3", "--root-descriptor", "uav", "1", "4",
        ];
        for (name, code, extra, dwords) in [
            ("plane-vs", plane_corners_vs(), &[][..], "12"),
            ("plane-steps-ps", plane_ps(true), &[][..], "12"),
            ("plane-floats-ps", plane_ps(false), &[][..], "12"),
            ("present-ps", present_ps(false), &[][..], "12"),
            ("present-clean-ps", present_ps(true), &[][..], "12"),
            ("card-compare-cs", card_compare_cs(), &root_views[..], "12"),
            ("card-compare-wide-cs", card_compare_wide_cs(), &root_views[..], "12"),
            ("card-gather-cs", card_gather_cs(), &root_views[..], "12"),
            ("clamp-cs", clamp_cs(), &clamp_views[..], "12"),
            ("clamp-fold-cs", clamp_fold_cs(), &clamp_views[..], "12"),
            ("clamp-mesh-x-cs", clamp_mesh_x_cs(false, false), &clamp_views[..], "12"),
            ("clamp-fold-mesh-x-cs", clamp_mesh_x_cs(true, false), &clamp_views[..], "12"),
            ("clamp-wide-cs", clamp_wide_cs(false, false, false), &clamp_views[..], "12"),
            ("clamp-fold-wide-cs", clamp_wide_cs(true, false, false), &clamp_views[..], "12"),
            ("clamp-wide-mesh-x-cs", clamp_wide_cs(false, false, true), &clamp_views[..], "12"),
            ("clamp-fold-wide-mesh-x-cs", clamp_wide_cs(true, false, true), &clamp_views[..], "12"),
            ("ambient-fill-cs", ambient_cs(false, false), &[][..], "16"),
            ("ambient-hold-cs", ambient_cs(false, true), &[][..], "16"),
            ("ambient-sky-fill-cs", ambient_cs(true, false), &[][..], "16"),
            ("ambient-sky-hold-cs", ambient_cs(true, true), &[][..], "16"),
            ("ambient-gi-gather-cs", ambient_gi_gather_cs(), &gi_views[..], "8"),
            ("ambient-gi-gather-follow-cs", ambient_gi_gather_follow_cs(), &gi_views[..], "8"),
            ("ambient-gi-apply-cs", ambient_gi_apply_cs(), &gi_views[..], "8"),
            ("sampler-place-cs", sampler_place_cs(false), &[][..], "0"),
            ("sampler-place-cmp-cs", sampler_place_cs(true), &[][..], "0"),
            ("cache-census-cs", cache_census_cs(false), &census_views[..], "4"),
            ("cache-census-uav-cs", cache_census_cs(true), &census_uav_views[..], "4"),
            ("mixer-floor-cs", mixer_floor_cs(0), &floor_srv_views[..], "8"),
            ("mixer-floor-uav-cs", mixer_floor_cs(7), &floor_uav_views[..], "8"),
            ("volume-cap-cs", volume_cap_cs(), &gi_views[..], "8"),
            ("rt-indices-cs", rt_indices_cs(), &root_views[..], "8"),
        ] {
            let (input, glsl) = (dir.join(format!("{name}.dxil")), dir.join(format!("{name}.glsl")));
            std::fs::write(&input, &code).unwrap();
            let out = std::process::Command::new(&tool)
                .arg(&input)
                .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", dwords])
                .args(extra)
                .args(["--glsl", "--output"])
                .arg(&glsl)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{name}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if std::env::var_os("VICTORY_DXIL_SPIRV_SHOW").is_some() {
                eprintln!("== {name}\n{}", std::fs::read_to_string(&glsl).unwrap_or_default());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// PSV0's bindings: (kind, register, DXIL resource kind) each.
    fn psv_bindings(code: &[u8]) -> Vec<(u32, u32, u32)> {
        let psv = parts(code).part(FourCC::PSV0).unwrap().data;
        let count = u32::from_le_bytes(psv[52..56].try_into().unwrap()) as usize;
        (0..count)
            .map(|n| {
                let at = 60 + 24 * n;
                let word = |k: usize| u32::from_le_bytes(psv[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                (word(0), word(2), word(4))
            })
            .collect()
    }

    fn sfi0(code: &[u8]) -> u64 {
        u64::from_le_bytes(parts(code).part(FourCC::SFI0).unwrap().data.try_into().unwrap())
    }

    /// The ray query probe: 64 threads, ray tracing tier 1.1 declared
    /// (SFI0), the structure a root SRV of kind 16 (`t1`) or a view from the
    /// heap, the records a root UAV (`u2`). No other shader of ours
    /// declares tier 1.1.
    #[test]
    fn the_ray_query_probe_declares_its_structure_and_tier_1_1() {
        const TIER_1_1: u64 = 0x10_0000;
        const HEAP: u64 = 0x200_0000;
        for heap in [false, true] {
            let cs = ray_query_probe_cs(heap);
            assert_eq!(program(&cs), [0x66, 0, 5, 0]);
            let psv = parts(&cs).part(FourCC::PSV0).unwrap().data;
            assert_eq!(psv[4 + 36..4 + 48], [64, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
            let want: &[(u32, u32, u32)] = if heap {
                &[(2, 0, 13), (7, 2, 11)]
            } else {
                &[(2, 0, 13), (3, 1, 16), (7, 2, 11)]
            };
            assert_eq!(psv_bindings(&cs), want, "heap {heap}");
            assert_ne!(sfi0(&cs) & TIER_1_1, 0);
            assert_eq!(sfi0(&cs) & HEAP != 0, heap);
        }
        assert_ne!(ray_query_probe_cs(false), ray_query_probe_cs(true));
        assert_eq!(ray_query_probe_cs(true), ray_query_probe_cs(true));
        for code in [
            plane_corners_vs(),
            plane_ps(true),
            plane_ps(false),
            present_ps(false),
            present_ps(true),
            card_compare_cs(),
            card_compare_wide_cs(),
            card_gather_cs(),
            clamp_cs(),
            ambient_cs(false, false),
            ambient_cs(true, true),
        ] {
            assert_eq!(sfi0(&code) & TIER_1_1, 0);
        }
    }

    /// dxil-spirv takes the ray query probe in its forms (the structure a
    /// root SRV, which vkd3d-proton passes by address; from the heap as a
    /// descriptor; from the heap as an address in a buffer, `--ssbo-rtas`,
    /// as vkd3d-proton binds heap structures without heap lowering), the
    /// SPIR-V validates (`--validate`, Vulkan 1.3), and it holds the ray
    /// query instructions every operation stands for. Skipped without
    /// `VICTORY_DXIL_SPIRV`.
    #[test]
    fn dxil_spirv_takes_the_ray_query_probe() {
        let Some(tool) = std::env::var_os("VICTORY_DXIL_SPIRV") else {
            eprintln!("VICTORY_DXIL_SPIRV names no dxil-spirv; skipped");
            return;
        };
        // SPIR-V opcodes (`SPV_KHR_ray_query`) and what they stand for.
        const WANT: [(u32, &str); 15] = [
            (4473, "OpRayQueryInitializeKHR (TraceRayInline)"),
            (4477, "OpRayQueryProceedKHR (Proceed)"),
            (4474, "OpRayQueryTerminateKHR (Abort)"),
            (4476, "OpRayQueryConfirmIntersectionKHR (CommitNonOpaqueTriangleHit)"),
            (4479, "OpRayQueryGetIntersectionTypeKHR (CandidateType, CommittedStatus)"),
            (6018, "OpRayQueryGetIntersectionTKHR (CommittedRayT)"),
            (6019, "OpRayQueryGetIntersectionInstanceCustomIndexKHR (CommittedInstanceID)"),
            (6020, "OpRayQueryGetIntersectionInstanceIdKHR (CommittedInstanceIndex)"),
            (6022, "OpRayQueryGetIntersectionGeometryIndexKHR (CommittedGeometryIndex)"),
            (6023, "OpRayQueryGetIntersectionPrimitiveIndexKHR (CommittedPrimitiveIndex)"),
            (6024, "OpRayQueryGetIntersectionBarycentricsKHR (CommittedTriangleBarycentrics)"),
            (6025, "OpRayQueryGetIntersectionFrontFaceKHR (CommittedTriangleFrontFace)"),
            (6031, "OpRayQueryGetIntersectionObjectToWorldKHR (CommittedObjectToWorld3x4)"),
            (6032, "OpRayQueryGetIntersectionWorldToObjectKHR (CommittedWorldToObject3x4)"),
            (4472, "OpTypeRayQueryKHR"),
        ];
        let dir = std::env::temp_dir().join(format!("victory-rq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out_uav = ["--root-descriptor", "uav", "1", "2"];
        for (name, heap, extra) in [
            ("rq-root", false, &["--root-descriptor", "srv", "1", "1"][..]),
            ("rq-heap", true, &[][..]),
            ("rq-heap-ssbo", true, &["--ssbo-rtas"][..]),
        ] {
            let (input, spv) = (dir.join(format!("{name}.dxil")), dir.join(format!("{name}.spv")));
            std::fs::write(&input, ray_query_probe_cs(heap)).unwrap();
            let run = |extra_out: &[&str], output: &std::path::Path| {
                std::process::Command::new(&tool)
                    .arg(&input)
                    .args(["--validate", "--bindless", "--root-constant", "0", "0", "0", "16"])
                    .args(out_uav)
                    .args(extra)
                    .args(extra_out)
                    .arg("--output")
                    .arg(output)
                    .output()
                    .unwrap()
            };
            let out = run(&[], &spv);
            assert!(
                out.status.success(),
                "{name}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let bytes = std::fs::read(&spv).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            assert_eq!(words[0], 0x0723_0203, "{name}: not SPIR-V");
            // The instructions after the five header words: (opcode, operands).
            let mut ops: Vec<(u32, &[u32])> = Vec::new();
            let mut at = 5;
            while at < words.len() {
                let (len, code) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                assert!(len > 0 && at + len <= words.len(), "{name}: bad instruction at word {at}");
                ops.push((code, &words[at + 1..at + len]));
                at += len;
            }
            for (code, what) in WANT {
                assert!(ops.iter().any(|o| o.0 == code), "{name}: no {what}");
            }
            // Both intersection-type reads: the candidate's (0) and the
            // committed one's (1), given as constants.
            assert!(ops.iter().filter(|o| o.0 == 4479).count() >= 2, "{name}");
            // OpCapability RayQueryKHR; the root form makes its structure
            // from the address (OpConvertUToAccelerationStructureKHR).
            assert!(ops.iter().any(|o| o.0 == 17 && o.1 == [4472]), "{name}: no RayQueryKHR capability");
            assert_eq!(ops.iter().any(|o| o.0 == 4447), name != "rq-heap", "{name}: structure from an address");
            if std::env::var_os("VICTORY_DXIL_SPIRV_SHOW").is_some() {
                let glsl = dir.join(format!("{name}.glsl"));
                run(&["--glsl"], &glsl);
                eprintln!("== {name}\n{}", std::fs::read_to_string(&glsl).unwrap_or_default());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
