//! Cube arrays read as cube arrays (`VICTORY_CUBE_ARRAYS=1`, off by
//! default; `victory-gpu`'s `cube_arrays.rs` counts the views the title
//! makes and the programs that read them, with `count` those alone).
//!
//! The console compiler writes an access of a `TextureCube` as a cube one
//! (`dim:SQ_RSRC_IMG_CUBE`): the address is the face coordinates
//! (`v_cubesc_f32`/`v_cubetc_f32` over `|v_cubema_f32|`, plus 1.5) and the
//! face (`v_cubeid_f32`), which the lowering turns back into the direction
//! the host samples a cube with (`Lower::cube_direction`). An access of a
//! `TextureCubeArray` it writes as one of a 2D array
//! (`dim:SQ_RSRC_IMG_2D_ARRAY`) through the cube array's own descriptor,
//! with the same face coordinates and, as the slice, the face plus 8 times
//! the cube's (rounded) index: the hardware finds the cube and the face in
//! that one number. revictory f60e7a7 worked this out against the console
//! compiler's output (their `crates/victory-shader/src/emit/cube.rs`, GPL-3
//! as this tree). Taken from there: the form itself, the arithmetic that
//! takes the slice apart ([`apart`]: the cube is the slice's eighths
//! rounded down, the face the rest; their `cube_array_coords`), which
//! instructions the rule takes ([`reads`]), and that a compiler's note of
//! another kind forbids what the address suggests ([`loads`]). Found here:
//! the faces as a set grown until it holds ([`faces`]: copies and joins of
//! any depth, `v_add_f32`, a negated direction in `v_cubeid_f32`), the
//! three looks of [`count`], and the size query's layers.
//!
//! The host's view of such a descriptor is the cube array view the title
//! made (`victory-gpu` gives every view the title's own dimension). Without
//! the rule the lowering declares the access a `Texture2DArray`'s against
//! that view (a mismatch of dimension, whose result Direct3D leaves
//! undefined), with coordinates in [1, 2] and a slice of face + 8 x cube
//! where the array's layers are face + 6 x cube: what a host makes of it
//! is its own affair, and at best a face of another cube for every cube
//! but the first (revictory saw reflection probes read cube 0 for cube k).
//!
//! With the rule a 2D-array sample, gather, level query or size query whose
//! descriptor is a cube array's is declared a `TextureCubeArray`'s (DXIL's
//! kind 9): the slice operand is taken apart into the cube (its eighths,
//! rounded down) and the face (the rest), the direction rebuilt from the
//! face coordinates as for a cube, and the cube given as the fourth
//! coordinate. Explicit gradients select a level as a cube's do
//! (`VICTORY_CUBE_LOD_EXACT`). A size query's third channel is the count of
//! faces (6 x the host's count of cubes): the console's size query counts
//! layers, and what the program does with that number (it divides by 6 for
//! HLSL's count of cubes, if it wants one) it then does to the right one.
//! The descriptor's own words read as numbers (`Lower::descriptor_data`)
//! are rebuilt the same way: a cube's type, its layers the faces.
//!
//! Which descriptors are cube arrays' ([`loads`]): those some 2D-array
//! sample, gather or level query reads at a slice made by `v_cubeid_f32`
//! (the face alone, a copy of it, it plus something by `v_add_f32`, or it
//! plus 8.0 times something: `v_mac_f32`/`v_fmac_f32` into it,
//! `v_fma_f32`/`v_mad_f32` with it as the addend, with no modifier on the
//! face), and those the compiler itself noted as a `TextureCubeArray`
//! beside the program (`crate::native::load_notes`). A note of another
//! kind for the descriptor's load says it is none, whatever the address
//! looks like. HLSL has no way to ask for a face id, so only the compiler's
//! own cube code makes one: a 2D array a title indexes by a face it
//! computed itself is compares and selects, and stays a 2D array.
//!
//! In Grand Theft Auto VI (`shaders.rpf`, 25,676 programs translated) the
//! rule changes 9 pixel programs, one sample each, all of them noted by
//! the compiler and told by their slice too: the point and capsule lights
//! (`PSPointLight_280504c2` 55e52a40b5d79b20, `PSCapsuleLight_280504c2`
//! a885ba5d98ce46bf, and their `AtmosphericVolumetric` and
//! `UnderwaterVolumetric` forms 5d4389902b7a1230, 84d690628d0f4d29,
//! 3418d12baef02f3c, 9ef4880c6edb2123), which sample three channels of a
//! cube array at a cube a byte of the light's record names (`v_cubeid_f32
//! v57, ...`, `v_mac_f32 v57, 8.0, v53`, 55e52a40b5d79b20 at 0x15c8), and
//! the cube blits (`PS_BlitCube_71cf0ef0` 025ba56957ddb59c,
//! `PS_BlitCubeViewport_37240377` 5796e2f20004e805: `v_add_f32 v9, 0, v0`
//! for the first cube; `PS_GenerateCube_c011b153` a728ac4985075dac). None
//! asks a cube array's size, gathers from one or asks its level.
//!
//! shortcut: a descriptor the program picks per lane (`Source::Fetched`),
//! or whose face reaches the access through a join of unlike values, stays
//! a 2D array's (as without the rule).
//!
//! The switch is part of the shader cache key (`victory-gpu`'s
//! `shader_cache.rs`), held only while it is on.

use std::collections::HashSet;

use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};
use crate::native::LoadNote;
use crate::resource::{Descriptor, Role, Site, Source};

/// DXIL's resource kind of a `TextureCubeArray`.
pub const KIND: u32 = 9;
/// The image dimension of a 2D array (`SQ_RSRC_IMG_2D_ARRAY`).
const ARRAY_2D: u8 = 5;
/// 8.0: what the cube's index is multiplied by in the slice operand.
const EIGHT: u32 = 0x4100_0000;
/// The slice operand's step from one cube to the next, and its inverse
/// (both exact in an f32).
pub(crate) const STEP: f32 = 8.0;
pub(crate) const PER_STEP: f32 = 0.125;

/// A cube array access's slice operand (the face plus [`STEP`] x the
/// cube) taken apart: the cube, then the face. The model of what the
/// lowering writes (`emit::lower`'s `Lower::slice_apart`, which a test runs
/// against this on numbers): the cube is the slice's eighths rounded down,
/// the face what is left. Every product here is exact, so a slice the
/// compiler's code made (a face 0 to 5 plus 8 x a whole cube) comes apart
/// into exactly those two.
pub fn apart(slice: f32) -> (f32, f32) {
    let cube = (slice * PER_STEP).floor();
    (cube, slice - cube * STEP)
}
/// A note's class of a shader resource view.
const NOTED_SRV: u8 = 0;

/// `VICTORY_CUBE_ARRAYS`'s value: on for `1` or `on`, off for unset, empty,
/// `0` or `off`; `Err` for anything else (off then; the host logs it, and
/// takes `count` for its counters alone).
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// Whether the rule is applied.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_CUBE_ARRAYS").ok().as_deref()).unwrap_or(false))
}

/// `VICTORY_CUBE_ARRAYS_WHY=1` (diagnostics): the lowering says each access
/// it takes as a cube array's on standard error (`CUBE-ARRAY <program>
/// <offset> <instruction>`, and what told it), for offline listings
/// (`victory translate`).
pub(crate) fn why() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CUBE_ARRAYS_WHY").is_some())
}

thread_local! {
    /// The descriptor loads the compiler noted for the program being
    /// lowered on this thread ([`with_notes`]).
    static NOTES: std::cell::RefCell<Vec<LoadNote>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `lower` with `notes` as the program's noted descriptor loads.
pub(crate) fn with_notes<R>(notes: Vec<LoadNote>, lower: impl FnOnce() -> R) -> R {
    let before = NOTES.replace(notes);
    let r = lower();
    NOTES.set(before);
    r
}

/// The notes [`with_notes`] set for this thread's lowering.
pub(crate) fn notes() -> Vec<LoadNote> {
    NOTES.with_borrow(Clone::clone)
}

/// The notes of `stage`'s program in a `DXIL` part's data, none if they do
/// not read (they are a hint: a program translates without them). The
/// first program of that stage among the part's blobs: for the stage of
/// the translated program (`crate::native::translated_program`: the first
/// vertex, pixel, compute or mesh program) that is the translated program
/// itself, also where a part holds two of one stage (a test in `native.rs`
/// holds the two rules together).
pub fn notes_of(part: &[u8], stage: crate::HwStage) -> Vec<LoadNote> {
    crate::native::load_notes(part)
        .ok()
        .and_then(|all| all.into_iter().find(|n| n.0 == stage))
        .map(|n| n.1)
        .unwrap_or_default()
}

/// Whether an image instruction of this name through a cube array's
/// descriptor is lowered as a cube array's: what HLSL has for a
/// `TextureCubeArray` (samples, gathers, the level and size queries; no
/// loads or stores).
pub(crate) fn reads(name: &str) -> bool {
    matches!(name, "image_get_lod" | "image_get_resinfo")
        || ["image_sample", "image_gather"].iter().any(|family| name.starts_with(family))
}

/// The same for the accesses whose slice operand tells a cube array (a
/// size query has none).
fn addressed(name: &str) -> bool {
    reads(name) && name != "image_get_resinfo"
}

/// No modifier on the operands or the result (as `rooms.rs` asks of the
/// instructions it follows).
fn plain(f: &Valu) -> bool {
    f.neg == 0 && f.abs == 0 && f.omod == 0 && !f.clamp && f.dpp.is_none() && f.sdwa.is_none()
}

/// The value an instruction's operand reads, if it is one register dword.
fn read_of(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
        _ => None,
    }
}

fn insts(p: &Program) -> impl Iterator<Item = (Site, &Inst)> {
    p.blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| ((b, i), inst)))
}

/// The values that are a cube face as the console compiler computes one
/// for a cube array's slice operand: `v_cubeid_f32`'s, a copy of one, one
/// plus something (`v_add_f32`) or plus 8.0 times something, and a join of
/// nothing but such values.
fn faces(p: &Program) -> HashSet<Value> {
    // Registers that hold 8.0 (a move of the literal).
    let mut eights = HashSet::new();
    for (_, inst) in insts(p) {
        let moved = match &inst.fields {
            Fields::Sop { dst: Some(dst), src, .. } if inst.name() == "s_mov_b32" => src.first().map(|s| (*dst, *s)),
            Fields::Valu(f) if inst.name() == "v_mov_b32" && plain(f) => f.dst.zip(f.src.first().copied()),
            _ => None,
        };
        if let Some((dst, Operand::Literal(EIGHT))) = moved {
            let written = match dst {
                Operand::Vector { reg, dwords: 1 } => inst.write(Reg::V(reg)),
                Operand::Scalar { code, dwords: 1 } => inst.write(Reg::S(code)),
                _ => None,
            };
            eights.extend(written);
        }
    }
    let eight = |inst: &Inst, op: Option<&Operand>| match op {
        Some(Operand::Literal(EIGHT)) => true,
        Some(&op) => read_of(inst, op).is_some_and(|v| eights.contains(&v)),
        None => false,
    };
    let mut faces: HashSet<Value> = HashSet::new();
    loop {
        let mut added = Vec::new();
        for (_, inst) in insts(p) {
            let Fields::Valu(f) = &inst.fields else { continue };
            let Some(Operand::Vector { reg, dwords: 1 }) = f.dst else { continue };
            let Some(new) = inst.write(Reg::V(reg)) else { continue };
            if faces.contains(&new) {
                continue;
            }
            let face = |op: Option<&Operand>| op.and_then(|&op| read_of(inst, op)).is_some_and(|v| faces.contains(&v));
            let scaled = eight(inst, f.src.first()) || eight(inst, f.src.get(1));
            let is = match inst.name() {
                // (Of any direction: the title's point lights negate one
                // of its components in the instruction.)
                "v_cubeid_f32" => f.omod == 0 && !f.clamp && f.dpp.is_none() && f.sdwa.is_none(),
                _ if !plain(f) => false,
                "v_mov_b32" => face(f.src.first()),
                // The face plus something (0 for the first cube, as the
                // title's cube blits have it).
                "v_add_f32" => face(f.src.first()) || face(f.src.get(1)),
                // dst = src0 * src1 + dst
                "v_mac_f32" | "v_fmac_f32" => scaled && inst.read(Reg::V(reg)).is_some_and(|v| faces.contains(&v)),
                // dst = src0 * src1 + src2
                "v_fma_f32" | "v_mad_f32" => scaled && face(f.src.get(2)),
                _ => false,
            };
            if is {
                added.push(new);
            }
        }
        for block in &p.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_))
                    && !faces.contains(&phi.value)
                    && phi.args.iter().any(|a| *a != phi.value)
                    && phi.args.iter().all(|a| *a == phi.value || faces.contains(a))
                {
                    added.push(phi.value);
                }
            }
        }
        if added.is_empty() {
            return faces;
        }
        faces.extend(added);
    }
}

/// The scalar loads of `source`'s descriptors.
fn loads_of(source: &Source) -> impl Iterator<Item = Site> + '_ {
    source.leaves().into_iter().filter_map(|l| match *l {
        Source::Loaded { load, .. } => Some(load),
        _ => None,
    })
}

/// The 2D-array image accesses of `p` the rule may take ([`reads`]), each
/// with its descriptor's source.
fn accesses<'a>(p: &'a Program, descriptors: &'a [Descriptor]) -> impl Iterator<Item = (&'a Inst, &'a Source)> {
    descriptors.iter().filter(|d| d.role == Role::Resource).filter_map(|d| {
        let inst = p.blocks.get(d.site.0)?.insts.get(d.site.1)?;
        let Fields::Image { dim: ARRAY_2D, .. } = &inst.fields else {
            return None;
        };
        reads(inst.name()).then_some((inst, &d.source))
    })
}

/// The scalar loads (`s_load_dword*`) of `p` whose descriptor is a cube
/// array's (see the module): `descriptors` are the program's
/// (`crate::resource::Resources::descriptors`), `notes` what the compiler
/// noted of its descriptor loads.
pub fn loads(p: &Program, descriptors: &[Descriptor], notes: &[LoadNote]) -> HashSet<Site> {
    let noted = noted(p, notes);
    // What the compiler said of a load decides it, either way.
    let said = |load: &Site| noted.get(load).map(|&kind| u32::from(kind) == KIND);
    let mut found: HashSet<Site> = noted.keys().copied().filter(|load| said(load) == Some(true)).collect();
    let faces = faces(p);
    if !faces.is_empty() {
        // The loads it said nothing of, by the address of an access.
        for (inst, source) in accesses(p, descriptors) {
            if matches!(&inst.fields, Fields::Image { a16: false, .. }) && sliced(inst, &faces) {
                found.extend(loads_of(source).filter(|load| said(load).is_none()));
            }
        }
    }
    found
}

/// The kinds the compiler noted, by scalar load: views only, at a load of
/// the code.
fn noted(p: &Program, notes: &[LoadNote]) -> std::collections::HashMap<Site, u8> {
    let mut noted = std::collections::HashMap::new();
    if !notes.is_empty() {
        for (site, inst) in insts(p) {
            if inst.name().starts_with("s_load_dword")
                && let Some(n) = notes.iter().find(|n| n.at as usize == inst.machine.offset && n.class == NOTED_SRV)
            {
                noted.insert(site, n.kind);
            }
        }
    }
    noted
}

/// What tells that `source` is a cube array's descriptor, in words (for
/// [`why`]'s listing).
pub(crate) fn told_by(p: &Program, descriptors: &[Descriptor], notes: &[LoadNote], source: &Source) -> &'static str {
    let slice = among(&loads(p, descriptors, &[]), source);
    let note = loads_of(source).any(|l| noted(p, notes).get(&l).is_some_and(|&k| u32::from(k) == KIND));
    match (slice, note) {
        (true, true) => "by its slice and the compiler's note",
        (true, false) => "by its slice (no note)",
        (false, true) => "by the compiler's note alone",
        (false, false) => "by nothing",
    }
}

/// Whether the descriptor `source` is one of the cube arrays' `loads`.
pub(crate) fn among(loads: &HashSet<Site>, source: &Source) -> bool {
    !loads.is_empty() && loads_of(source).any(|l| loads.contains(&l))
}

/// How many image accesses of `p` the rule lowers as a cube array's.
pub fn taken(p: &Program, descriptors: &[Descriptor], notes: &[LoadNote]) -> usize {
    let loads = loads(p, descriptors, notes);
    accesses(p, descriptors).filter(|a| among(&loads, a.1)).count()
}

/// Whether `code` (a program's words) holds what a cube array's access is
/// made of: a `v_cubeid_f32` and a 2D-array image instruction. Words taken
/// one by one, a literal that looks like either among them: a first look
/// that spares most programs the others ([`count`]).
fn may_read(code: &[u8]) -> bool {
    // VOP3 (bits 26-31 110101) opcode 0x144; MIMG (111100), its dimension
    // in bits 3-5.
    let (mut cubeid, mut array) = (false, false);
    for w in code.as_chunks::<4>().0 {
        let w = u32::from_le_bytes(*w);
        cubeid |= w >> 16 == 0xD544;
        array |= w >> 26 == 0x3C && (w >> 3 & 7) == u32::from(ARRAY_2D);
    }
    cubeid && array
}

/// Whether some 2D-array access of `p` takes a slice a cube face makes
/// (as [`loads`] asks of the accesses whose descriptors are known): the
/// second look, which needs the program's values but not its descriptors.
fn faced(p: &Program) -> bool {
    let faces = faces(p);
    !faces.is_empty()
        && insts(p).any(|(_, inst)| {
            matches!(&inst.fields, Fields::Image { dim: ARRAY_2D, a16: false, .. }) && sliced(inst, &faces)
        })
}

/// Whether image access `inst` is one whose slice operand tells a cube
/// array and takes an address from `faces`.
fn sliced(inst: &Inst, faces: &HashSet<Value>) -> bool {
    addressed(inst.name()) && address(inst).flatten().any(|v| faces.contains(&v))
}

/// The value each register of image access `inst`'s address holds (`None`
/// for one the instruction does not read, and for an operand that is no
/// register).
fn address(inst: &Inst) -> impl Iterator<Item = Option<Value>> + '_ {
    let operands = match &inst.fields {
        Fields::Image { addr, .. } => addr.as_slice(),
        _ => &[],
    };
    operands.iter().flat_map(move |operand| {
        let (first, dwords) = match *operand {
            Operand::Vector { reg, dwords } => (reg, dwords),
            _ => (0, 0),
        };
        let registers = (0..dwords).map(move |k| inst.read(Reg::V(first + k)));
        // (an operand that is no register: one place, no value)
        registers.chain((dwords == 0).then_some(None))
    })
}

/// How many image accesses of the translated program of shader container
/// `container` the rule lowers as a cube array's (whether it is on or
/// not): for the host's counters and offline listings. 0 for a container
/// the earlier stages refuse. In three looks, each sparing most programs
/// the next: the words ([`may_read`]), the values ([`faced`]), then the
/// descriptors; a program with a note of a cube array goes to the last.
pub fn count(container: &[u8]) -> usize {
    let found = || -> Result<usize, crate::ShaderError> {
        let c = crate::Container::parse(container)?;
        let Some(dxil) = c.part(crate::FourCC::DXIL) else {
            return Ok(0);
        };
        let mut programs = crate::native_programs(dxil.data)?;
        let Some(native) = crate::native::translated_program(&mut programs) else {
            return Ok(0);
        };
        let notes = notes_of(dxil.data, native.stage);
        let noted = notes.iter().any(|n| u32::from(n.kind) == KIND);
        if !noted && !may_read(&native.code) {
            return Ok(0);
        }
        let p = crate::spill::build(native)?;
        if !noted && !faced(&p) {
            return Ok(0);
        }
        let st = crate::structure::structure(&p);
        let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
        Ok(taken(&p, &res.descriptors, &notes))
    };
    found().unwrap_or(0)
}

/// Test programs' words (`emit::lower`'s tests lower them, [`tests`] look
/// for their cube arrays).
#[cfg(test)]
pub(crate) mod words {
    /// `name dst, src0` (VOP1), `src0` an operand code (256 + n: `v<n>`,
    /// 255 with `lit`: a literal).
    pub(crate) fn vop1(op: u32, dst: u32, src0: u32, lit: Option<u32>) -> Vec<u32> {
        let mut w = vec![0x7E00_0000 | dst << 17 | op << 9 | src0];
        w.extend(lit);
        w
    }

    /// `name dst, src0, v<vsrc1>` (VOP2).
    pub(crate) fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32, lit: Option<u32>) -> Vec<u32> {
        let mut w = vec![op << 25 | dst << 17 | vsrc1 << 9 | src0];
        w.extend(lit);
        w
    }

    /// `name dst, src0, src1, src2` (VOP3; a VOP1 opcode at 0x180 + op, a
    /// VOP2 one at 0x100 + op), `abs` and `neg` per source.
    pub(crate) fn vop3(op: u32, dst: u32, src: [u32; 3], abs: u32, neg: u32) -> Vec<u32> {
        vec![0xD400_0000 | op << 16 | abs << 8 | dst, neg << 29 | src[2] << 18 | src[1] << 9 | src[0]]
    }

    pub(crate) const LITERAL: u32 = 255;
    pub(crate) const V_MOV_B32: u32 = 0x01;
    pub(crate) const V_RNDNE_F32: u32 = 0x23;
    pub(crate) const V_RCP_F32: u32 = 0x2a;
    pub(crate) const V_ADD_F32: u32 = 0x03;
    pub(crate) const V_MAC_F32: u32 = 0x1f;
    pub(crate) const V_MAD_F32: u32 = 0x141;
    pub(crate) const V_CUBEID_F32: u32 = 0x144;
    pub(crate) const V_CUBESC_F32: u32 = 0x145;
    pub(crate) const V_CUBETC_F32: u32 = 0x146;
    pub(crate) const V_CUBEMA_F32: u32 = 0x147;
    pub(crate) const V_FMA_F32: u32 = 0x14b;

    pub(crate) fn v(n: u32) -> u32 {
        256 + n
    }

    /// How a program makes the slice operand of [`sample`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) enum Slice {
        /// As the console compiler does for a cube array: `v_cubeid_f32`,
        /// then `v_mac_f32 face, 8.0, slice` (the title's
        /// `PSPointLight_280504c2`, 55e52a40b5d79b20 at 0x15c8-0x1600).
        Compiled,
        /// The same with `v_fma_f32 face, slice, s<8.0>, face`.
        Fused,
        /// The face alone (cube 0).
        Face,
        /// The face plus 0 by `v_add_f32` (cube 0, as the title's
        /// `PS_BlitCube_71cf0ef0` has it at 0x90).
        Added,
        /// A number that names the same texel, made with no cube
        /// instruction.
        Number(f32),
        /// The face through a modifier (`v_mad_f32 ... ` with `abs`): not
        /// the compiler's form.
        Modified,
    }

    /// The direction (`dir.x`, -`dir.y`, `dir.z`) of cube `cube` sampled
    /// from a 2D-array access (the title's point lights negate the second
    /// component in the cube instructions, so these do): v3-v5 `dir`, v6
    /// the cube (rounded), v0-v1 the face coordinates, v2 the slice operand
    /// by `slice`; then `image_sample_lz v10, v[0:2], s[16:23], s[24:27]
    /// dmask:0x1 dim:2D_ARRAY`.
    pub(crate) fn sample(dir: [f32; 3], cube: f32, slice: Slice) -> Vec<u32> {
        let mut w = Vec::new();
        for (k, x) in dir.iter().enumerate() {
            w.extend(vop1(V_MOV_B32, 3 + k as u32, LITERAL, Some(x.to_bits())));
        }
        w.extend(vop1(V_MOV_B32, 6, LITERAL, Some(cube.to_bits())));
        let d = [v(3), v(4), v(5)];
        w.extend(vop3(V_CUBEMA_F32, 7, d, 0, 2));
        w.extend(vop3(V_CUBESC_F32, 0, d, 0, 2));
        w.extend(vop3(V_CUBETC_F32, 1, d, 0, 2));
        w.extend(vop3(0x180 + V_RCP_F32, 7, [v(7), 128, 128], 1, 0)); // 1 / |2 x major|
        w.extend(vop1(V_MOV_B32, 8, LITERAL, Some(1.5f32.to_bits())));
        w.extend(vop3(V_FMA_F32, 0, [v(0), v(7), v(8)], 0, 0));
        w.extend(vop3(V_FMA_F32, 1, [v(1), v(7), v(8)], 0, 0));
        w.extend(vop1(V_RNDNE_F32, 6, v(6), None));
        match slice {
            Slice::Compiled => {
                w.extend(vop3(V_CUBEID_F32, 2, d, 0, 2));
                w.extend(vop2(V_MAC_F32, 2, LITERAL, 6, Some(super::EIGHT)));
            }
            Slice::Fused => {
                w.extend(vop3(V_CUBEID_F32, 2, d, 0, 2));
                w.extend([0xBE9C_03FF, super::EIGHT]); // s_mov_b32 s28, 8.0
                w.extend(vop3(V_FMA_F32, 2, [v(6), 28, v(2)], 0, 0));
            }
            Slice::Face => w.extend(vop3(V_CUBEID_F32, 2, d, 0, 2)),
            Slice::Added => {
                w.extend(vop3(V_CUBEID_F32, 9, d, 0, 2));
                w.extend(vop2(V_ADD_F32, 2, 128, 9, None));
            }
            Slice::Number(x) => w.extend(vop1(V_MOV_B32, 2, LITERAL, Some(x.to_bits()))),
            Slice::Modified => {
                w.extend(vop3(V_CUBEID_F32, 2, d, 0, 2));
                w.extend([0xBE9C_03FF, super::EIGHT]);
                w.extend(vop3(V_MAD_F32, 2, [v(6), 28, v(2)], 4, 0));
            }
        }
        w.extend([0xF000_0128 | 0x27 << 18, 0x00C4_0A00]);
        w
    }

    /// `s[16:23]` a view and `s[24:27]` a sampler from the tables in
    /// `s[4:5]` and `s[6:7]` (`s0`, `s1` the tables' addresses).
    pub(crate) const TABLES: [u32; 8] = [
        0xBE84_0300, 0xBE85_0380, // s[4:5] = view table
        0xBE86_0301, 0xBE87_0380, // s[6:7] = sampler table
        0xF40C_0402, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[4:5], 0
        0xF408_0603, 0xFA00_0000, // s_load_dwordx4 s[24:27], s[6:7], 0
    ];
    /// The byte offset of [`TABLES`]' view load.
    pub(crate) const VIEW_LOAD: u32 = 16;
    /// `image_get_resinfo v11, v15, s[16:23] dmask:0x7 dim:2D_ARRAY`
    /// (`v15` the level).
    pub(crate) const SIZE: [u32; 2] = [0xF000_0728 | 0x0E << 18, 0x0004_0B0F];
    pub(crate) const S_ENDPGM: u32 = 0xBF81_0000;
}

#[cfg(test)]
mod tests {
    use super::words::{self, Slice};
    use super::*;
    use crate::native::{HwStage, RootParam, RootType};

    /// The cube arrays' loads of a program that samples as `slice` says and
    /// asks the size, with `notes`.
    fn found(slice: Slice, notes: &[LoadNote]) -> (usize, usize) {
        let mut w = words::TABLES.to_vec();
        w.extend(words::vop1(words::V_MOV_B32, 15, 128, None));
        w.extend(words::sample([1.0, 0.25, -0.1], 1.0, slice));
        w.extend(words::SIZE);
        w.push(words::S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 32).unwrap();
        let names: Vec<&str> = insts(&p).map(|i| i.1.name()).collect();
        for name in ["v_cubema_f32", "v_cubesc_f32", "v_cubetc_f32", "v_rcp_f32", "v_rndne_f32", "image_sample_lz"] {
            assert!(names.contains(&name), "{name}: {names:?}");
        }
        assert_eq!(names[names.len() - 2], "image_get_resinfo", "{names:?}");
        let table = |user_data, slot| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot,
        };
        let layout = [table(0, 0), table(1, 1)];
        let res = crate::resource::track(&p, &layout, HwStage::Cs, None).unwrap();
        assert_eq!(may_read(&code), !matches!(slice, Slice::Number(_)));
        assert_eq!(faced(&p), !matches!(slice, Slice::Number(_) | Slice::Modified));
        (loads(&p, &res.descriptors, notes).len(), taken(&p, &res.descriptors, notes))
    }

    fn note(kind: u8, class: u8) -> LoadNote {
        LoadNote { at: words::VIEW_LOAD, class, kind, register: 0, space: 0 }
    }

    #[test]
    fn a_slice_the_cube_face_makes_tells_a_cube_array() {
        // The sample and the size query through the same descriptor.
        assert_eq!(found(Slice::Compiled, &[]), (1, 2));
        assert_eq!(found(Slice::Fused, &[]), (1, 2));
        assert_eq!(found(Slice::Face, &[]), (1, 2));
        assert_eq!(found(Slice::Added, &[]), (1, 2));
        // No cube instruction, or one behind a modifier: a 2D array.
        assert_eq!(found(Slice::Number(9.0), &[]), (0, 0));
        assert_eq!(found(Slice::Modified, &[]), (0, 0));
    }

    #[test]
    fn the_compilers_note_decides_where_there_is_one() {
        // Noted a cube array: one without the cube instructions too.
        assert_eq!(found(Slice::Number(9.0), &[note(9, 0)]), (1, 2));
        // Noted a 2D array: one whatever the address looks like.
        assert_eq!(found(Slice::Compiled, &[note(7, 0)]), (0, 0));
        // A note of another class, or at no load of the code, says nothing.
        assert_eq!(found(Slice::Compiled, &[note(14, 3)]), (1, 2));
        assert_eq!(found(Slice::Number(9.0), &[note(9, 1)]), (0, 0));
        let elsewhere = LoadNote { at: words::VIEW_LOAD + 4, ..note(9, 0) };
        assert_eq!(found(Slice::Number(9.0), &[elsewhere]), (0, 0));
        // One of another load (the sampler's here) is no access's.
        let sampler = LoadNote { at: words::VIEW_LOAD + 8, ..note(9, 0) };
        assert_eq!(found(Slice::Number(9.0), &[sampler]).1, 0);
    }

    /// The slice the console compiler's code makes (the face, 0 to 5, plus
    /// 8 x the cube) comes apart into that cube and that face, exactly,
    /// for every face of the first cubes and of far ones; and the two are
    /// not each other's (a cube array read at cube = face would pass a
    /// test of one of them alone).
    #[test]
    fn a_slice_comes_apart_into_its_cube_and_its_face() {
        for cube in (0..64).chain([255, 2047, 65535]) {
            for face in 0..6 {
                let (c, f) = (cube as f32, face as f32);
                // As `v_mac_f32 face, 8.0, cube` and as a fused multiply-add.
                for slice in [f + 8.0 * c, c.mul_add(8.0, f)] {
                    assert_eq!(apart(slice), (c, f), "cube {cube} face {face}");
                }
                // The layer of the host's cube array it stands for.
                let (c, f) = apart(f + 8.0 * c);
                assert_eq!(6.0 * c + f, (6 * cube + face) as f32);
            }
        }
        // The two unused faces of a step belong to the cube before.
        assert_eq!(apart(7.0), (0.0, 7.0));
        assert_eq!(apart(8.0), (1.0, 0.0));
        assert_eq!((STEP * PER_STEP, STEP.to_bits()), (1.0, EIGHT));
    }

    /// What the rule takes: samples, gathers and the two queries, of any
    /// form; no load, store or atomic.
    #[test]
    fn the_accesses_a_cube_array_has() {
        for name in ["image_sample", "image_sample_lz", "image_sample_d_cl_o", "image_gather4", "image_gather4_c_lz", "image_get_lod", "image_get_resinfo"] {
            assert!(reads(name), "{name}");
            assert_eq!(addressed(name), name != "image_get_resinfo", "{name}");
        }
        for name in ["image_load", "image_load_mip", "image_store", "image_atomic_add", "image_get_lod_x", "image_bvh64_intersect_ray", "buffer_load_format_x"] {
            assert!(!reads(name), "{name}");
        }
    }

    #[test]
    fn values_of_the_variable() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("")), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("off")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some(" on ")), Ok(true));
        assert!(parse(Some("count")).is_err());
        assert!(parse(Some("2")).is_err());
    }

    /// A count of what the rule takes in a folder of title containers (as
    /// `VICTORY_SHADER_SAVE` writes them): `VICTORY_CENSUS_DIR=<folder>`
    /// and `VICTORY_CENSUS_OUT=<file>` (one line per program [`count`]
    /// looks at in full; with `VICTORY_CENSUS_ALL` set, per program with a
    /// `v_cubeid_f32` and a 2D-array access, each access with what makes
    /// its address and the compiler's note); else skipped. [`count`] is
    /// checked against it for every file.
    #[test]
    fn census_of_cube_array_reads() {
        let (Some(dir), Some(out)) = (std::env::var_os("VICTORY_CENSUS_DIR"), std::env::var_os("VICTORY_CENSUS_OUT"))
        else {
            eprintln!("VICTORY_CENSUS_DIR or VICTORY_CENSUS_OUT not set; skipped");
            return;
        };
        let mut files: Vec<std::path::PathBuf> =
            std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect();
        files.sort();
        let (mut lines, mut programs, mut total) = (Vec::new(), 0, 0);
        for path in &files {
            let Ok(bytes) = std::fs::read(path) else { continue };
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let line = census_line(&bytes);
            assert_eq!(count(&bytes), line.as_ref().and_then(|l| l.0).unwrap_or(0), "{name}");
            let Some(line) = line else { continue };
            if let Some(n) = line.0 {
                programs += 1;
                total += n;
            }
            lines.push(format!("{name} {}", line.1));
        }
        eprintln!("cube arrays: {} files, {programs} programs read one ({total} accesses), {} lines", files.len(), lines.len());
        std::fs::write(out, lines.join("\n") + "\n").unwrap();
    }

    /// What [`census_of_cube_array_reads`] says of a container: the count
    /// of accesses taken (if any) and the line; `None` for a program with
    /// nothing of a cube array about it.
    fn census_line(container: &[u8]) -> Option<(Option<usize>, String)> {
        let c = crate::Container::parse(container).ok()?;
        let dxil = c.part(crate::FourCC::DXIL)?;
        let mut programs = crate::native_programs(dxil.data).ok()?;
        let native = crate::native::translated_program(&mut programs)?;
        let notes = notes_of(dxil.data, native.stage);
        let noted = notes.iter().filter(|n| u32::from(n.kind) == KIND).count();
        if !may_read(&native.code) && noted == 0 {
            return None;
        }
        let p = crate::spill::build(native).ok()?;
        // (what `count` looks at in full)
        if !faced(&p) && noted == 0 && std::env::var_os("VICTORY_CENSUS_ALL").is_none() {
            return None;
        }
        let st = crate::structure::structure(&p);
        let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).ok()?;
        let cube_arrays = loads(&p, &res.descriptors, &notes);
        let without_notes = loads(&p, &res.descriptors, &[]);
        let taken = taken(&p, &res.descriptors, &notes);
        let faces = faces(&p);
        // Every 2D-array access: its name, whether it is taken, the note
        // of its descriptor's load, and what makes its address.
        let defs: std::collections::HashMap<Value, &Inst> =
            insts(&p).flat_map(|(_, i)| i.writes.iter().map(move |w| (w.1, i))).collect();
        let mut detail = Vec::new();
        for (inst, source) in accesses(&p, &res.descriptors) {
            let Fields::Image { a16, dmask, .. } = &inst.fields else { continue };
            let made: Vec<String> = address(inst)
                .map(|v| match v {
                    Some(v) if faces.contains(&v) => format!("FACE({})", defs.get(&v).map_or("phi", |d| d.name())),
                    Some(v) => defs.get(&v).map_or("phi-or-input", |d| d.name()).to_owned(),
                    None => "?".to_owned(),
                })
                .collect();
            let noted: Vec<String> = loads_of(source)
                .map(|l| {
                    let at = p.blocks[l.0].insts[l.1].machine.offset;
                    notes.iter().find(|n| n.at as usize == at).map_or("-".to_owned(), |n| format!("{}/{}", n.class, n.kind))
                })
                .collect();
            detail.push(format!(
                "[{:#x} {} dmask {dmask:#x}{} {} note {} addr {}]",
                inst.machine.offset,
                inst.name(),
                if *a16 { " a16" } else { "" },
                if among(&cube_arrays, source) { "TAKEN" } else { "left" },
                noted.join(","),
                made.join(",")
            ));
        }
        Some((
            (taken > 0).then_some(taken),
            format!(
                "{:?} taken {taken} loads {} (by the address alone {}) notes {} (kind 9: {noted}) {}",
                native.stage,
                cube_arrays.len(),
                without_notes.len(),
                notes.len(),
                detail.join(" ")
            ),
        ))
    }
}
