//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! any E+0x1c  u64 the descriptor loads the compiler noted ([`load_notes`]),
//!             payload-relative: u64 (0xDEADBEEF_DEADBEEF seen), u64 table,
//!             u32 its bytes, u32 (7 seen); the table's entries of 16 B:
//!             u32 byte offset of the `s_load_dword*` in the code, u8 (1
//!             seen), u8 class (0 SRV, 1 UAV, 2 CBV, 3 sampler), u8 the
//!             view's kind as DXIL numbers them (9 a cube array), u8 0,
//!             u32 register, u32 space
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! Merged stages keep their stage data in another layout (not read).
//!
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u32_at, u64_at};

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const ENTRY_SIZE: u64 = 20;
/// `s0`-`s105`: the SGPRs a program can address (106 on is VCC).
const SGPRS: u32 = 106;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => index + 8,
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
}

impl NativeProgram {
    /// Changes words of [`Self::code`] (diagnostics, `VICTORY_SHADER_PATCH`:
    /// [`diagnostic_patches`]); [`Self::patched_code`] then starts from the
    /// changed code. Fails on a word that is not a whole aligned one of the
    /// code.
    pub fn patch_words(&mut self, patches: &[CodePatch]) -> Result<(), ShaderError> {
        for p in patches {
            let word = self
                .code
                .get_mut(p.at..p.at.saturating_add(4))
                .filter(|_| p.at.is_multiple_of(4))
                .ok_or(Malformed("a VICTORY_SHADER_PATCH word outside the code"))?;
            let old = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            word.copy_from_slice(&((old & !p.clear) | p.set).to_le_bytes());
        }
        Ok(())
    }

    /// The code with each render target's export patched for its full
    /// 32-bit format, so exports carry the shader's values unconverted (as
    /// the console does at pipeline creation for that format).
    pub fn patched_code(&self) -> Vec<u8> {
        let mut code = self.code.clone();
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = p.offset as usize * 4;
                for (i, word) in p.code.iter().enumerate() {
                    code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        code
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        let (ids, info) = self.system_sgprs();
        let end = ids.into_iter().chain([info]).flatten().map(|s| s + 1).max();
        end.unwrap_or(0).max(self.user_sgprs()) + (self.rsrc2 & 1) as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3). `TIDIG_COMP_CNT` is a
    /// 2-bit field, but a thread id has only three components: 3 loads x, y
    /// and z as 2 does, and v3 stays an ordinary VGPR (belobug 765712f4;
    /// before, v3 was read as a fourth component DXIL does not have).
    /// `VICTORY_THREAD_ID_THREE=0` gives the old count; the shader cache
    /// keys on it.
    pub fn thread_id_vgprs(&self) -> u8 {
        let field = (self.rsrc2 >> 11 & 3) as u8;
        if thread_id_three() { field.min(2) + 1 } else { field + 1 }
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// `VICTORY_THREAD_ID_THREE=0`: a `TIDIG_COMP_CNT` of 3 gives four thread
/// id components as before ([`ComputeIo::thread_id_vgprs`]).
fn thread_id_three() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_ID_THREE").is_none_or(|v| v != "0"))
}

/// One word of a program's code changed before translation: `(word &
/// !clear) | set` at byte `at` (diagnostics, [`diagnostic_patches`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodePatch {
    pub at: usize,
    pub clear: u32,
    pub set: u32,
}

/// Diagnostics, off unless set: `VICTORY_SHADER_PATCH=<hash>:<offset>:<clear>:<set>,...`
/// (all hexadecimal, `0x` optional) changes one word of the machine code of
/// the program a container is translated for (its vertex, pixel, compute
/// or mesh program, as `emit::translate` picks it) before translation, to
/// see what a part of a shader does to the picture. `<hash>` is the
/// container's hash as the log names it (`hash=`, the first 16 digits of
/// its blake3; a prefix matches), `<offset>` the word's byte offset in the
/// program's code (as `at 0x...` in translation failures and in
/// disassembly), then the bits cleared and the bits set. Entries that do
/// not parse are left out. Used by `victory-gpu`'s shader cache (which
/// keys its entries on the variable) and `victory translate`.
pub fn diagnostic_patches() -> &'static [(String, CodePatch)] {
    static PATCHES: std::sync::OnceLock<Vec<(String, CodePatch)>> = std::sync::OnceLock::new();
    PATCHES.get_or_init(|| {
        std::env::var("VICTORY_SHADER_PATCH").map_or_else(|_| Vec::new(), |v| parse_patches(&v))
    })
}

fn parse_patches(list: &str) -> Vec<(String, CodePatch)> {
    let hex = |x: &str| {
        let x = x.trim();
        u64::from_str_radix(x.strip_prefix("0x").unwrap_or(x), 16).ok()
    };
    list.split(',')
        .filter_map(|entry| {
            let mut f = entry.split(':');
            let hash = f.next()?.trim().to_lowercase();
            let (at, clear, set) = (hex(f.next()?)?, hex(f.next()?)?, hex(f.next()?)?);
            if f.next().is_some() || hash.is_empty() || hex(&hash).is_none() {
                return None;
            }
            Some((
                hash,
                CodePatch {
                    at: usize::try_from(at).ok()?,
                    clear: u32::try_from(clear).ok()?,
                    set: u32::try_from(set).ok()?,
                },
            ))
        })
        .collect()
}

/// The [`diagnostic_patches`] for the container whose hash (hexadecimal, as
/// logged) is `hash`.
pub fn diagnostic_patches_for(hash: &str) -> Vec<CodePatch> {
    diagnostic_patches()
        .iter()
        .filter(|(h, _)| hash.starts_with(h.as_str()))
        .map(|(_, p)| *p)
        .collect()
}

/// The program a container is translated for: its first vertex, pixel,
/// compute or mesh program.
pub fn translated_program(programs: &mut [NativeProgram]) -> Option<&mut NativeProgram> {
    programs.iter_mut().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
        )
    })
}

/// `VICTORY_REGISTER_BOUNDS=0`: stage data whose registers lie past the
/// register files is read as before ([`registers_fit`]).
fn register_bounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REGISTER_BOUNDS").is_none_or(|v| v != "0"))
}

/// Registers the stage data names by 8-bit numbers must exist (belobug
/// 808e9217, 536aa296): resource tracking turns a root parameter's
/// user-data byte into an SGPR with [`HwStage::user_sgpr`] (8 more for the
/// merged and mesh stages) and the high half of a root descriptor at one
/// more, and I/O raising loads a vertex input's channel `c` from
/// `v[vgpr + c]`. Past the register files those adds overflowed: a panic
/// in debug builds, a wrapped register that misattributes inputs in
/// release. A compute program's parameters at or past its user SGPR
/// count sit in a table in memory ([`crate::spill`]), not in SGPRs.
fn registers_fit(stage: HwStage, layout: &[RootParam], io: &StageIo) -> Result<(), ShaderError> {
    let in_memory = |p: &RootParam| match io {
        StageIo::Cs(cs) => p.user_data >= cs.user_sgprs(),
        _ => false,
    };
    if layout.iter().filter(|p| !in_memory(p)).any(|p| {
        let first = u32::from(p.user_data) + u32::from(stage.user_sgpr(0));
        u64::from(first) + u64::from(p.sgprs.max(1)) > u64::from(SGPRS)
    }) {
        return Err(Malformed("root parameter outside the SGPRs"));
    }
    if let StageIo::Vs { inputs, .. } = io
        && inputs.iter().any(|i| {
            i.mask
                .checked_ilog2()
                .is_some_and(|last| u32::from(i.vgpr) + last > u32::from(u8::MAX))
        })
    {
        return Err(Malformed("vertex input outside the VGPRs"));
    }
    Ok(())
}

/// The native programs in a `DXIL` part's data; empty for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if u32_at(part, at)? != KIND_NATIVE {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        let blob = bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?;
        out.extend(programs(&unpack(blob)?)?);
    }
    Ok(out)
}

/// A scalar load of one descriptor as the console compiler noted it in the
/// program's stage data (see the module; it notes some loads, not all).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadNote {
    /// Byte offset of the `s_load_dword*` in the program's code.
    pub at: u32,
    /// 0 SRV, 1 UAV, 2 CBV, 3 sampler.
    pub class: u8,
    /// The view's kind by DXIL's numbers: 1 Texture1D, 2 Texture2D,
    /// 3 Texture2DMS, 4 Texture3D, 5 TextureCube, 6 Texture1DArray,
    /// 7 Texture2DArray, 8 Texture2DMSArray, 9 TextureCubeArray, 10 a typed
    /// buffer, 11 a raw one, 12 a structured one, 13 CBuffer, 14 a sampler.
    pub kind: u8,
    pub register: u32,
    pub space: u32,
}

const STAGE_NOTES: usize = 0x1c;
const NOTES_HEADER: u64 = 0x18;
const NOTE_SIZE: usize = 16;
/// More notes than any program has descriptor loads: a table past this is
/// not one.
const MAX_NOTES: usize = 4096;

/// The [`LoadNote`]s of each native program of a `DXIL` part's data, by its
/// stage, in [`native_programs`]' order; empty for the PC layout. A program
/// whose stage data names no table (or one out of bounds) has none: the
/// notes are a hint (`crate::cube_arrays`), nothing a translation needs.
/// revictory f60e7a7 (`native.rs`, `program_notes`) found the table.
pub fn load_notes(part: &[u8]) -> Result<Vec<(HwStage, Vec<LoadNote>)>, ShaderError> {
    let mut out = Vec::new();
    for blob in native_blobs(part)? {
        let fssm = unpack(blob)?;
        if fssm.get(0..4) != Some(b"FSSM") {
            return Err(Malformed("native blob lacks FSSM magic"));
        }
        let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
        for (stage, at) in SLOTS {
            let start = u64_at(payload, at)?;
            if start == ABSENT {
                continue;
            }
            let record = bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
            let code_len = u64_at(record, 8)?;
            let table = || -> Option<&[u8]> {
                let stage_data = bytes(payload, start + RECORD_SIZE, STAGE_NOTES as u64 + 8)?;
                // (0 where a program's stage data keeps something else there)
                let at = u64_at(stage_data, STAGE_NOTES).ok().filter(|&at| at != 0)?;
                let header = bytes(payload, at, NOTES_HEADER)?;
                let len = u32_at(header, 16).ok()? as usize;
                if len > MAX_NOTES * NOTE_SIZE || !len.is_multiple_of(NOTE_SIZE) {
                    return None;
                }
                bytes(payload, u64_at(header, 8).ok()?, len as u64)
            };
            let mut notes: Vec<LoadNote> = table()
                .unwrap_or(&[])
                .as_chunks::<NOTE_SIZE>()
                .0
                .iter()
                .map(|e| LoadNote {
                    at: le32(e, 0),
                    class: e[5],
                    kind: e[6],
                    register: le32(e, 8),
                    space: le32(e, 12),
                })
                .collect();
            // An entry that names no instruction of the code: not this table.
            if notes.iter().any(|n| n.at % 4 != 0 || u64::from(n.at) >= code_len) {
                notes.clear();
            }
            out.push((stage, notes));
        }
    }
    Ok(out)
}

/// The packed native blobs a `DXIL` part's `XDAT` index lists; none for the
/// PC layout.
fn native_blobs(part: &[u8]) -> Result<Vec<&[u8]>, ShaderError> {
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if u32_at(part, at)? != KIND_NATIVE {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        out.push(bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?);
    }
    Ok(out)
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if blob.get(0..4) != Some(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(Malformed("implausible XBCH unpacked size"));
    }
    let stream =
        bytes(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, unpacked as usize)
        .map_err(|_| Malformed("XBCH stream does not inflate to its stated size"))?;
    if out.len() as u64 != unpacked {
        return Err(Malformed("XBCH stream does not inflate to its stated size"));
    }
    Ok(out)
}

fn programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if fssm.get(0..4) != Some(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(fssm, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
    if u64_at(fssm, 8)? != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = u64_at(payload, at)?;
        if start == ABSENT {
            continue;
        }
        let record =
            bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
        let code = bytes(payload, u64_at(record, 0)?, u64_at(record, 8)?)
            .ok_or(Malformed("native code out of bounds"))?;
        let vgprs = (u32_at(record, RECORD_REGS)? & 0x3FF) as u16;
        if vgprs > 256 {
            return Err(Malformed("implausible VGPR count"));
        }
        let table = |at: usize, count_at: usize| -> Result<&[u8], ShaderError> {
            let len = ENTRY_SIZE * u64::from(u32_at(record, count_at)?);
            if len == 0 {
                return Ok(&[]);
            }
            bytes(payload, u64_at(record, at)?, len)
                .ok_or(Malformed("FSSM root table out of bounds"))
        };
        let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| RootParam {
                root: RootType::from_raw(le32(e, 0)),
                table_offset_dwords: le32(e, 4),
                sgprs: le32(e, 8),
                base_register: le32(e, 12),
                user_data: e[16],
                slot: e[17],
            })
            .collect::<Vec<RootParam>>();
        let used = table(RECORD_USED, RECORD_COUNTS + 4)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| UsedResource {
                kind: match e[0] {
                    0 => ResourceType::Srv,
                    1 => ResourceType::Sampler,
                    2 => ResourceType::Cbv,
                    3 => ResourceType::Uav,
                    n => ResourceType::Other(n),
                },
                root: RootType::from_raw(e[1].into()),
                table_offset_dwords: le32(e, 4),
                lower_bound: le32(e, 8),
                stride: le32(e, 12),
                dwords: e[16],
                user_data: e[17],
                slot: e[18],
            })
            .collect();
        // The record is in bounds, so its end is too.
        let stage_data = &payload[(start + RECORD_SIZE) as usize..];
        let io = match stage {
            HwStage::Ps => ps_io(stage_data, code.len())?,
            HwStage::Vs => vs_io(stage_data)?,
            HwStage::Cs => StageIo::Cs(ComputeIo {
                rsrc2: u32_at(stage_data, CS_RSRC2)?,
                threads: [
                    u32_at(stage_data, CS_THREADS)?,
                    u32_at(stage_data, CS_THREADS + 4)?,
                    u32_at(stage_data, CS_THREADS + 8)?,
                ],
            }),
            HwStage::Ms => ms_io(stage_data, u32_at(record, RECORD_LDS)?)?,
            _ => StageIo::None,
        };
        if register_bounds() {
            registers_fit(stage, &layout, &io)?;
        }
        out.push(NativeProgram {
            stage,
            wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
            vgprs,
            layout,
            used,
            io,
            code: code.to_vec(),
        });
    }
    Ok(out)
}

/// The entries of `size` bytes from `at`, with their count at `count_at`.
fn semantics(data: &[u8], at: usize, size: usize, count_at: usize) -> Result<&[u8], ShaderError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    data.get(at..at + size * count as usize)
        .ok_or(Malformed("stage data out of bounds"))
}

fn ps_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(Malformed("implausible export patch size"));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = u32_at(data, at)?;
        if offset == u32::MAX {
            continue;
        }
        if (offset as usize + size) * 4 > code_len {
            return Err(Malformed("export patch outside the code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| u32_at(data, full + 4 * i))
            .collect::<Result<_, _>>()?;
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

fn vs_io(data: &[u8]) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            vgpr: e[3],
        })
        .collect();
    let outputs = semantics(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
        })
        .collect();
    Ok(StageIo::Vs { inputs, outputs })
}

fn ms_io(data: &[u8], lds_bytes: u32) -> Result<StageIo, ShaderError> {
    let StageIo::Vs { outputs, .. } = vs_io(data)? else {
        unreachable!()
    };
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: half(0),
        max_vertices: half(2),
        max_primitives: half(4),
        topology: info[7],
        lds_bytes,
    }))
}

/// For entries already sized by `as_chunks`.
fn le32(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

/// `data[offset..offset + len]` with untrusted 64-bit bounds.
fn bytes(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    data.get(start..start.checked_add(usize::try_from(len).ok()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS_CODE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    const PS_CODE: [u8; 4] = [9, 10, 11, 12];
    const VGPRS: u32 = 28;

    fn slot(stage: HwStage) -> usize {
        SLOTS.iter().find(|s| s.0 == stage).unwrap().1
    }

    /// Stage data: no semantics, and every export patch absent.
    const STAGE_DATA: usize = PS_PATCHES + MRTS * PATCH_BYTES;

    fn empty_stage_data() -> Vec<u8> {
        let mut data = vec![0; STAGE_DATA];
        for mrt in 0..MRTS {
            let at = PS_PATCHES + mrt * PATCH_BYTES;
            data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        data
    }

    /// Where a one-program blob's stage data starts.
    fn stage_data_at(blob: &[u8], stage: HwStage) -> usize {
        FSSM_HEADER
            + u64_at(blob, FSSM_HEADER + slot(stage)).unwrap() as usize
            + RECORD_SIZE as usize
    }

    /// FSSM blob with `programs` as (stage, code) pairs.
    fn fssm(programs: &[(HwStage, &[u8])]) -> Vec<u8> {
        let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
        payload.resize(slot(HwStage::Cs) + 8, 0);
        for (_, at) in SLOTS {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        for &(stage, code) in programs {
            let slot = slot(stage);
            let record = payload.len() as u64;
            payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
            let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
            payload.extend_from_slice(&code_at.to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
            let flags = if stage == HwStage::Ps { FLAG_WAVE32 } else { 0 };
            payload.extend_from_slice(&[0; 4]);
            payload.extend_from_slice(&flags.to_le_bytes());
            payload.resize(record as usize + RECORD_REGS, 0);
            payload.extend_from_slice(&(VGPRS | 31 << 20).to_le_bytes());
            payload.extend_from_slice(&empty_stage_data());
            payload.extend_from_slice(code);
        }
        let mut out = b"FSSM".to_vec();
        out.extend_from_slice(&FSSM_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn xbch(unpacked: &[u8]) -> Vec<u8> {
        let stream = miniz_oxide::deflate::compress_to_vec_zlib(unpacked, 6);
        let mut out = b"XBCH".to_vec();
        out.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        out.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        out.extend_from_slice(&(unpacked.len() as u64).to_le_bytes());
        out.extend_from_slice(&stream);
        out
    }

    /// `DXIL` part data: program header, XDAT index, then the blobs.
    fn part(blobs: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = vec![0u8; XDAT_OFFSET];
        out.extend_from_slice(b"XDAT");
        out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x24u32.to_le_bytes());
        let mut offset = out.len() + 12 * blobs.len();
        for (kind, blob) in blobs {
            for v in [*kind, offset as u32, blob.len() as u32] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            offset += blob.len();
        }
        for (_, blob) in blobs {
            out.extend_from_slice(blob);
        }
        out
    }

    #[test]
    fn finds_graphics_programs() {
        let native = xbch(&fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &PS_CODE)]));
        let data = part(&[(0x0a, b"xbop"), (KIND_NATIVE, &native)]);
        let found = native_programs(&data).unwrap();
        assert_eq!(
            found,
            [
                NativeProgram {
                    stage: HwStage::Vs,
                    wave64: true,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Vs {
                        inputs: vec![],
                        outputs: vec![],
                    },
                    code: VS_CODE.to_vec()
                },
                NativeProgram {
                    stage: HwStage::Ps,
                    wave64: false,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Ps {
                        inputs: vec![],
                        input_addr: 0,
                        db_shader_control: 0,
                        patches: vec![],
                    },
                    code: PS_CODE.to_vec()
                },
            ]
        );
    }

    #[test]
    fn reads_root_tables() {
        let mut blob = fssm(&[(HwStage::Ps, &PS_CODE)]);
        let record = FSSM_HEADER + u64_at(&blob, FSSM_HEADER + slot(HwStage::Ps)).unwrap() as usize;
        let tables = (blob.len() - FSSM_HEADER) as u64;
        // A table range in s9 (root slot 1), and an SRV read from it.
        for v in [3u32, 2, 1, 5] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[9, 1, 0, 0, 0, 3, 0, 0]);
        for v in [2u32, 5, 4] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[8, 9, 1, 0]);
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        blob[record + RECORD_LAYOUT..][..8].copy_from_slice(&tables.to_le_bytes());
        blob[record + RECORD_USED..][..8].copy_from_slice(&(tables + ENTRY_SIZE).to_le_bytes());
        blob[record + RECORD_COUNTS..][..8].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert_eq!(
            p.layout,
            [RootParam {
                root: RootType::Table,
                table_offset_dwords: 2,
                sgprs: 1,
                base_register: 5,
                user_data: 9,
                slot: 1
            }]
        );
        assert_eq!(
            p.used,
            [UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 2,
                lower_bound: 5,
                stride: 4,
                dwords: 8,
                user_data: 9,
                slot: 1
            }]
        );

        // belobug 808e9217: parameters must sit in SGPRs the program can
        // address: s9 plus 97 dwords ends at s105, one more is past it, and
        // so is a user-data byte past the SGPR file.
        let entry = FSSM_HEADER + tables as usize;
        let layout = |blob: &[u8]| native_programs(&part(&[(KIND_NATIVE, &xbch(blob))]));
        let mut wide = blob.clone();
        wide[entry + 8..entry + 12].copy_from_slice(&97u32.to_le_bytes());
        assert_eq!(layout(&wide).unwrap()[0].layout[0].sgprs, 97);
        wide[entry + 8..entry + 12].copy_from_slice(&98u32.to_le_bytes());
        assert!(layout(&wide).is_err());
        let mut far = blob.clone();
        far[entry + 16] = 0xFF;
        assert!(layout(&far).is_err());

        blob[record + RECORD_COUNTS] = 9;
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn reads_pixel_io_and_applies_the_full_export_patch() {
        let code = [0xBF80_0000u32; 4]; // s_nop
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut blob = fssm(&[(HwStage::Ps, &bytes)]);
        let e = stage_data_at(&blob, HwStage::Ps);
        // TEXCOORD in row 1 (xy), read as attr0, flat.
        blob[e + PS_INPUTS..][..8].copy_from_slice(&[6, 1, 3, 0, 0, 0, 1, 1]);
        blob[e + PS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
        blob[e + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + PS_PATCH_SIZE..][..4].copy_from_slice(&2u32.to_le_bytes());
        // MRT1 at dword 1: the 32_ABGR variant is `exp mrt1 v0-v3 done`.
        let patch = e + PS_PATCHES + PATCH_BYTES;
        blob[patch..][..4].copy_from_slice(&1u32.to_le_bytes());
        let full = patch + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        blob[full..][..8].copy_from_slice(&[0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let StageIo::Ps {
            inputs,
            input_addr,
            patches,
            ..
        } = &p.io
        else {
            panic!("{:?}", p.io)
        };
        let input = PsInput {
            usage: Usage::Generic,
            row: 1,
            mask: 3,
            attr: 0,
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        assert_eq!((&inputs[..], *input_addr), (&[input][..], 2));
        assert_eq!(patches.len(), 1);
        assert_eq!((patches[0].mrt, patches[0].offset), (1, 1));
        let patched = p.patched_code();
        assert_eq!(patched[..4], p.code[..4]);
        assert_eq!(patched[4..12], [0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);
        assert_eq!(patched[12..], p.code[12..]);

        blob[patch..][..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn finds_mesh_and_compute_programs() {
        for stage in [HwStage::Ms, HwStage::Cs] {
            let data = part(&[(KIND_NATIVE, &xbch(&fssm(&[(stage, &VS_CODE)])))]);
            let found = native_programs(&data).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].stage, stage);
        }
    }

    #[test]
    fn reads_mesh_outputs_and_limits() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // param0 is row 1 per vertex, param2 row 0 of the primitive signature.
        blob[e + VS_OUTPUTS..][..12].copy_from_slice(&[6, 1, 0, 0, 0, 0, 6, 0, 0x82, 0, 0, 0]);
        blob[e + VS_OUTPUT_COUNT..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + MS_CLIP_CNTL..][..4].copy_from_slice(&0x0040_000Fu32.to_le_bytes());
        // 128 lanes, 128 vertices, 64 primitives, 13 user SGPRs, triangles.
        blob[e + MS_INFO..][..8].copy_from_slice(&[0x80, 0, 0x80, 0, 0x40, 0, 13, 2]);
        let record = e - RECORD_SIZE as usize;
        blob[record + RECORD_LDS..][..4].copy_from_slice(&16u32.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let out = |row, param| VsOutput {
            usage: Usage::Generic,
            row,
            param,
            fp16: false,
            pack2: false,
        };
        assert_eq!(
            p.io,
            StageIo::Ms(MeshIo {
                outputs: vec![out(1, 0), out(0, 0x82)],
                clip_cntl: 0x0040_000F,
                threads: 128,
                max_vertices: 128,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 16,
            })
        );
    }

    #[test]
    fn compute_dispatch_settings() {
        // 5 user SGPRs, group id x and y, thread ids in v0-v1, 1 KiB LDS.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.user_sgprs(), 5);
        assert_eq!(cs.system_sgprs(), ([Some(5), Some(6), None], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (2, 1024));
        // 6 user SGPRs, all three group ids, v0-v2, no LDS.
        let cs = ComputeIo {
            rsrc2: 0x138C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.system_sgprs(), ([Some(6), Some(7), Some(8)], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (3, 0));
    }

    #[test]
    fn diagnostic_patches_change_one_word_of_the_code() {
        let list = parse_patches(
            "0123456789ABCDEF:4:ffff:0x12, 0123:0x8:0:80000000,bad,01:4:1,01:4:1:2:3,:4:1:2",
        );
        let at = |at, clear, set| CodePatch { at, clear, set };
        assert_eq!(
            list,
            [
                ("0123456789abcdef".to_owned(), at(4, 0xFFFF, 0x12)),
                ("0123".to_owned(), at(8, 0, 0x8000_0000)),
            ]
        );
        let mut p = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io: StageIo::None,
            code: [0xAAAA_BBBBu32, 0xCCCC_DDDD, 0xEEEE_FFFF]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        };
        p.patch_words(&[at(4, 0xFFFF, 0x12), at(8, 0xFFFF_0000, 0)]).unwrap();
        assert_eq!(
            p.code,
            [0xAAAA_BBBBu32, 0xCCCC_0012, 0x0000_FFFF]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        // Unaligned, or past the code: refused.
        assert!(p.patch_words(&[at(2, 0, 1)]).is_err());
        assert!(p.patch_words(&[at(12, 0, 1)]).is_err());
        assert!(p.patch_words(&[at(usize::MAX - 3, 0, 1)]).is_err());
    }

    /// belobug 765712f4.
    #[test]
    fn thread_id_count_three_is_still_three_components() {
        // TIDIG_COMP_CNT (bits 11-12) of 3: still x, y and z in v0-v2,
        // never a fourth component in v3.
        let cs = ComputeIo {
            rsrc2: 3 << 11,
            threads: [4, 4, 4],
        };
        assert_eq!(cs.thread_id_vgprs(), 3);
    }

    #[test]
    fn initialized_sgprs_covers_user_system_and_scratch() {
        // 5 user SGPRs, group ids x and y (s5, s6), no scratch: s0..=s6.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 7);
        // All three group ids after 6 user SGPRs, plus the info SGPR: s0..=s9.
        let cs = ComputeIo {
            rsrc2: 0x78C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 10);
        // The same with scratch enabled adds the wave offset: s0..=s10.
        let cs = ComputeIo {
            rsrc2: 0x78D,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 11);
    }

    #[test]
    fn reads_every_native_blob() {
        let es = xbch(&fssm(&[(HwStage::Es, &VS_CODE)]));
        let vs = xbch(&fssm(&[(HwStage::Vs, &VS_CODE)]));
        let data = part(&[(0x12, &[0; 16]), (KIND_NATIVE, &es), (KIND_NATIVE, &vs)]);
        let stages: Vec<_> = native_programs(&data)
            .unwrap()
            .iter()
            .map(|p| p.stage)
            .collect();
        assert_eq!(stages, [HwStage::Es, HwStage::Vs]);
    }

    /// The descriptor loads the compiler noted, where the stage data names
    /// their table; a program whose stage data names none has none.
    #[test]
    fn reads_the_noted_descriptor_loads() {
        let code = [0u8; 0x60];
        let mut blob = fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &code)]);
        let stage = stage_data_at(&blob, HwStage::Ps);
        // The header and two entries at the end of the payload.
        let header = (blob.len() - FSSM_HEADER) as u64;
        blob[stage + STAGE_NOTES..][..8].copy_from_slice(&header.to_le_bytes());
        blob.extend_from_slice(&ABSENT.to_le_bytes());
        blob.extend_from_slice(&(header + NOTES_HEADER).to_le_bytes());
        blob.extend_from_slice(&(2 * NOTE_SIZE as u32).to_le_bytes());
        blob.extend_from_slice(&7u32.to_le_bytes());
        for (at, class, kind, register) in [(0x54u32, 0u8, 9u8, 1u32), (0x5c, 3, 14, 0)] {
            blob.extend_from_slice(&at.to_le_bytes());
            blob.extend_from_slice(&[1, class, kind, 0]);
            blob.extend_from_slice(&register.to_le_bytes());
            blob.extend_from_slice(&2u32.to_le_bytes());
        }
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        let data = part(&[(KIND_NATIVE, &xbch(&blob))]);
        assert_eq!(
            load_notes(&data).unwrap(),
            vec![
                (HwStage::Vs, vec![]),
                (
                    HwStage::Ps,
                    vec![
                        LoadNote { at: 0x54, class: 0, kind: 9, register: 1, space: 2 },
                        LoadNote { at: 0x5c, class: 3, kind: 14, register: 0, space: 2 },
                    ]
                ),
            ]
        );
        // The programs themselves read as before.
        assert_eq!(native_programs(&data).unwrap().len(), 2);
        // An entry past the code, or a table past the payload: no notes, no
        // error.
        let entry = FSSM_HEADER + (header + NOTES_HEADER) as usize;
        let mut past = blob.clone();
        past[entry..entry + 4].copy_from_slice(&0x60u32.to_le_bytes());
        blob[stage + STAGE_NOTES..][..8].copy_from_slice(&(payload + 64).to_le_bytes());
        for bad in [past, blob] {
            let notes = load_notes(&part(&[(KIND_NATIVE, &xbch(&bad))])).unwrap();
            assert!(notes.iter().all(|n| n.1.is_empty()), "{notes:?}");
        }
        assert!(load_notes(&[0u8; 64]).unwrap().is_empty());
    }

    /// `blob` (an FSSM) with a notes table of `entries` (code offset, kind;
    /// all of class 0) for its program of `stage`.
    fn noted(mut blob: Vec<u8>, stage: HwStage, entries: &[(u32, u8)]) -> Vec<u8> {
        let stage = stage_data_at(&blob, stage);
        let header = (blob.len() - FSSM_HEADER) as u64;
        blob[stage + STAGE_NOTES..][..8].copy_from_slice(&header.to_le_bytes());
        blob.extend_from_slice(&ABSENT.to_le_bytes());
        blob.extend_from_slice(&(header + NOTES_HEADER).to_le_bytes());
        blob.extend_from_slice(&((entries.len() * NOTE_SIZE) as u32).to_le_bytes());
        blob.extend_from_slice(&7u32.to_le_bytes());
        for &(at, kind) in entries {
            blob.extend_from_slice(&at.to_le_bytes());
            blob.extend_from_slice(&[1, 0, kind, 0]);
            blob.extend_from_slice(&[0; 8]);
        }
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        blob
    }

    /// The notes `crate::cube_arrays::notes_of` hands the lowering are the
    /// translated program's own. It picks them by stage (the first program
    /// of that stage among all blobs) where [`translated_program`] picks
    /// the first vertex, pixel, compute or mesh program: the same one,
    /// since a program of the translated one's stage ahead of it would
    /// have been translated instead. So with two programs of one stage the
    /// second's notes are never the first's, and a vertex program is not
    /// handed the notes of the pixel program after it (a note of a cube
    /// array alone makes a descriptor one).
    #[test]
    fn the_notes_handed_on_are_the_translated_programs() {
        let note = |at, kind| LoadNote { at, class: 0, kind, register: 0, space: 0 };
        let (long, short) = ([0u8; 0x60], [0u8; 0x40]);
        // Two pixel programs in two blobs, each with a note of its own.
        let first = noted(fssm(&[(HwStage::Ps, &long)]), HwStage::Ps, &[(0x54, 9)]);
        let second = noted(fssm(&[(HwStage::Ps, &short)]), HwStage::Ps, &[(0x10, 7)]);
        let data = part(&[(KIND_NATIVE, &xbch(&first)), (KIND_NATIVE, &xbch(&second))]);
        let mut programs = native_programs(&data).unwrap();
        assert_eq!(programs.iter().map(|p| p.code.len()).collect::<Vec<_>>(), [0x60, 0x40]);
        assert_eq!(load_notes(&data).unwrap(), [(HwStage::Ps, vec![note(0x54, 9)]), (HwStage::Ps, vec![note(0x10, 7)])]);
        let translated = translated_program(&mut programs).unwrap();
        assert_eq!((translated.stage, translated.code.len()), (HwStage::Ps, 0x60));
        assert_eq!(crate::cube_arrays::notes_of(&data, translated.stage), [note(0x54, 9)]);
        // The other way round: still the first's.
        let data = part(&[(KIND_NATIVE, &xbch(&second)), (KIND_NATIVE, &xbch(&first))]);
        let mut programs = native_programs(&data).unwrap();
        let translated = translated_program(&mut programs).unwrap();
        assert_eq!(translated.code.len(), 0x40);
        assert_eq!(crate::cube_arrays::notes_of(&data, translated.stage), [note(0x10, 7)]);
        // A stage that is not translated ahead, then a vertex and a pixel
        // program in one blob, the pixel one noted: the vertex program is
        // translated, with no notes.
        let es = fssm(&[(HwStage::Es, &VS_CODE)]);
        let pair = noted(fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &long)]), HwStage::Ps, &[(0x54, 9)]);
        let data = part(&[(KIND_NATIVE, &xbch(&es)), (KIND_NATIVE, &xbch(&pair))]);
        let mut programs = native_programs(&data).unwrap();
        let translated = translated_program(&mut programs).unwrap();
        assert_eq!(translated.stage, HwStage::Vs);
        assert!(crate::cube_arrays::notes_of(&data, translated.stage).is_empty());
        assert_eq!(crate::cube_arrays::notes_of(&data, HwStage::Ps), [note(0x54, 9)]);
        // As many note lists as programs, in the programs' order.
        let stages: Vec<HwStage> = load_notes(&data).unwrap().into_iter().map(|n| n.0).collect();
        assert_eq!(stages, programs.iter().map(|p| p.stage).collect::<Vec<_>>());
    }

    #[test]
    fn pc_layout_has_none() {
        assert!(native_programs(&[0u8; 64]).unwrap().is_empty());
        assert!(
            native_programs(&part(&[(0x0a, b"xbop")]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_corrupt_blobs() {
        let good = xbch(&fssm(&[(HwStage::Ls, &VS_CODE)]));
        let corrupt = |at: usize, byte: u8| {
            let mut blob = good.clone();
            blob[at] = byte;
            native_programs(&part(&[(KIND_NATIVE, &blob)]))
        };
        assert!(corrupt(4, 9).is_err(), "unknown version");
        assert!(corrupt(16, 0xFF).is_err(), "stated size");
        assert!(corrupt(XBCH_HEADER + 2, 0xFF).is_err(), "zlib stream");
        assert!(native_programs(&part(&[(KIND_NATIVE, &good[..20])])).is_err());

        let mut bad_record = fssm(&[(HwStage::Ls, &VS_CODE)]);
        let at = FSSM_HEADER + slot(HwStage::Ls);
        bad_record[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&bad_record))])).is_err());
    }

    /// belobug 536aa296.
    #[test]
    fn rejects_vertex_inputs_past_the_vgprs() {
        let vs = fssm(&[(HwStage::Vs, &VS_CODE)]);
        let e = stage_data_at(&vs, HwStage::Vs);
        // One input in v252 or v253: x-w of v252 end at v255 and fit; from
        // v253, w would be v256.
        let input = |vgpr: u8, mask: u8| {
            let mut blob = vs.clone();
            blob[e + VS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
            blob[e + VS_INPUTS..][..5].copy_from_slice(&[0, 0, mask, vgpr, 0]);
            native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))]))
        };
        assert!(input(252, 0xf).is_ok());
        assert!(input(255, 0x1).is_ok());
        assert!(input(255, 0).is_ok(), "no channel is loaded");
        for (vgpr, mask) in [(253, 0xf), (255, 0x2)] {
            assert!(
                matches!(
                    input(vgpr, mask),
                    Err(Malformed("vertex input outside the VGPRs"))
                ),
                "v{vgpr} mask {mask:#x}"
            );
        }
    }

    /// A compute program's parameters past its user SGPRs are in memory
    /// (`spill.rs`): no SGPR bound applies to them.
    #[test]
    fn spilled_compute_parameters_need_no_sgprs() {
        let p = RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 200,
            base_register: 0,
            user_data: 16,
            slot: 0,
        };
        let io = |user_sgprs: u32| {
            StageIo::Cs(ComputeIo {
                rsrc2: user_sgprs << 1,
                threads: [1, 1, 1],
            })
        };
        assert!(registers_fit(HwStage::Cs, &[p], &io(2)).is_ok());
        assert!(registers_fit(HwStage::Cs, &[p], &io(17)).is_err());
    }

    #[test]
    fn rejects_truncated_oversized_and_bad_checksum_xbch_streams() {
        let plain = fssm(&[(HwStage::Vs, &VS_CODE)]);
        let good = xbch(&plain);
        assert_eq!(unpack(&good).unwrap(), plain);

        // Truncated zlib stream (drop last byte, update packed length).
        let mut truncated = good[..good.len() - 1].to_vec();
        let new_packed = (truncated.len() - XBCH_HEADER) as u64;
        truncated[8..16].copy_from_slice(&new_packed.to_le_bytes());
        assert!(unpack(&truncated).is_err());

        // Stated unpacked size smaller than the inflated output.
        let mut oversized = good.clone();
        oversized[16..24].copy_from_slice(&((plain.len() - 1) as u64).to_le_bytes());
        assert!(unpack(&oversized).is_err());

        // Stated unpacked size larger than the inflated output.
        let mut underfilled = good.clone();
        underfilled[16..24].copy_from_slice(&((plain.len() + 1) as u64).to_le_bytes());
        assert!(unpack(&underfilled).is_err());

        // Corrupt Adler-32 trailer.
        let mut bad_adler = good.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert!(unpack(&bad_adler).is_err());
    }
}
