//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
///
/// R9G9B9E5_SHAREDEXP (67) likewise: the console renders to it (the
/// title's 1920x1080 target with unordered access as a Series S, made just
/// before it loads its upscaler); D3D12 on PC only samples it. There
/// R11G11B10_FLOAT (26) stands in: as small (32 bits), unsigned floats in
/// the same three channels, alpha reading 1 as from the original; each
/// channel has its own exponent but a shorter mantissa (6, 6, 5 bits
/// against 9). (Ported from local/shaders d84d23c4.)
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    {
        use windows::Win32::Graphics::Direct3D12::*;
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: another stands in");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// The formats [`target_format`] gives a stand-in where the host refuses
/// them, and the stand-in.
const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 26)];

/// Which of [`STAND_INS`] the host refuses, asked of it at the first.
static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();

/// For an offline check, with no host to ask: [`target_format`] answers
/// as on a host that refuses every format of [`STAND_INS`] (NVIDIA under
/// vkd3d-proton, which refuses the 16-bit ones; no PC host renders to
/// R9G9B9E5). False if the host was asked before.
pub(crate) fn assume_stand_ins() -> bool {
    REFUSED.set([true; 3]).is_ok()
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

/// For `VICTORY_RETIRE_LAG`'s bound (`crate::host::retire`).
impl crate::host::CardBytes for std::sync::Arc<HostTexture> {
    fn card_bytes(&self) -> u64 {
        self.bytes
    }
}

impl crate::host::CardBytes for std::sync::Arc<Twin> {
    fn card_bytes(&self) -> u64 {
        self.colour.bytes + self.plane.as_ref().map_or(0, |plane| plane.bytes)
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the uses counted in `PLANES[2]`, since the start: the planes given
/// their twin's contents before the draw or dispatch that used them
/// (`VICTORY_PLANE_NOW`, `crate::host::HostList::planes_now`).
pub(crate) static PLANES_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The colour twin of title texture `this`, if it has one.
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // Past the cap on host texture memory there is no twin (its views stay
    // null).
    if !crate::vram::admit(planned_bytes(&d), crate::vram::Use::Unordered, &d) {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let admitted = crate::vram::admit(planned_bytes(&d), crate::vram::Use::Unordered, &d);
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = admitted.then(|| unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        });
        if let Some(Err(e)) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, crate::vram::Origin::Twin, None))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, crate::vram::Origin::Twin, None)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.checked_next_multiple_of(PITCH)?).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let (mip, slice) = (index % mips, index / mips);
    if slice >= slices {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let width = desc
        .width
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block)?;
    let height = u64::from(desc.height)
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block)?;
    let depth = if desc.dimension == TEXTURE_3D {
        u32::from(desc.depth_or_array_size)
            .checked_shr(mip)
            .unwrap_or(0)
            .max(1)
    } else {
        1
    };
    let row_size = (width / block).checked_mul(element)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format: desc.format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.checked_next_multiple_of(PITCH)?).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "win64" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| {
            let index = first.checked_add(i)?;
            let (mut footprint, row_count, row_size) = subresource(d, index)?;
            let offset = end.checked_next_multiple_of(PLACEMENT)?;
            let pitch = u64::from(footprint.row_pitch);
            let lines = u64::from(row_count).checked_mul(u64::from(footprint.depth))?;
            let body = pitch.checked_mul(lines.saturating_sub(1))?;
            let next_end = offset.checked_add(body)?.checked_add(row_size)?;
            footprint.offset = offset;
            Some((footprint, row_count, row_size, next_end))
        });
        let (layout, row_count, row_size) = match one {
            Some((footprint, row_count, row_size, next_end)) => {
                end = next_end;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "win64" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "win64" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "win64" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "win64" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // A replay: at the address the capture recorded, zeroed, given back
        // to the replay's allocator (`crate::replay`).
        #[cfg(feature = "diagnostics")]
        if let Some(ptr) = crate::replay::fixed_memory(layout.size()) {
            return Ok(Memory {
                ptr,
                layout,
                attributes: Some(0),
            });
        }
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "win64" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "win64" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "win64" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "win64" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Its VRAM in the ledger (`crate::vram`), until it is dropped.
    counted: crate::vram::Counted,
    /// The title's top mips it was made without ([`mip_drop`]).
    pub(crate) dropped: u32,
    /// Made small for want of room ([`making_small`]): texture feedback may
    /// make it whole again ([`whole_copy`], [`swap_whole`]).
    pub(crate) small: bool,
    /// Made without top mips whose memory was not mapped
    /// ([`making_without`]): made whole once it is, room or not.
    pub(crate) partial: bool,
    /// `VICTORY_TEXTURE_LEVELS` (`crate::levels`): made from the first
    /// level the texture's views showed ([`levels_drop`]); a view of a
    /// more detailed level grows it ([`held_copy`]).
    pub(crate) held: bool,
    /// `VICTORY_PED_WATCH` (`crate::ped_watch`): a list that uploads into
    /// it was submitted.
    #[cfg(feature = "diagnostics")]
    pub(crate) uploaded: std::sync::atomic::AtomicBool,
    /// `VICTORY_TEXTURE_STANDIN` (`crate::standin`): the number of the
    /// first submission with an upload into it (0: none yet). A slot the
    /// title writes with a view of it shows it at once from then on.
    pub(crate) first_fill: std::sync::atomic::AtomicU64,
    /// The same number, noted whichever of those rules is on, where
    /// `crate::show_after` reads it (`crate::show_after::counting`: its
    /// rule on, or a diagnostics build; else it stays 0): a slot made from
    /// the copy before that submission has run shows what nothing was
    /// uploaded into. Apart from `first_fill`, which the stand-in and swap
    /// rules decide by.
    pub(crate) first_upload: std::sync::atomic::AtomicU64,
    /// `VICTORY_TEXTURE_STANDIN`: the print of the start of its title
    /// memory (`crate::standin::head_print`) when the last upload into it
    /// went to a submission (0: none noted).
    pub(crate) print: std::sync::atomic::AtomicU64,
    /// `VICTORY_TEXTURE_SWAP` (`crate::swap`): the same print, noted only
    /// by that rule ([`HostTexture::note_source`]): of the title memory
    /// its last upload of every subresource from there was made from (0:
    /// none, or a subresource holds what a copy on the card wrote). Apart
    /// from `print`, which shows a copy at the title's write by itself.
    pub(crate) source: std::sync::atomic::AtomicU64,
    /// The title memory its last upload of every subresource was made from
    /// (`crate::same`): what an upload of the same bytes would change
    /// nothing of. Noted only with `VICTORY_TEXTURE_SAME` or
    /// `VICTORY_TEXTURE_COUNTS` (`crate::same::noting`); else nothing, for
    /// good.
    holds: std::sync::Mutex<crate::same::Held>,
    /// The uploads into it recorded on lists not reset yet (counted with
    /// `VICTORY_TEXTURE_SAME` only): none is left out against what it
    /// holds while there is one.
    pub(crate) pending: crate::same::Pending,
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// It was asked for while the cap on host texture memory refused it
    /// (`crate::vram`): it is asked for again at its next use.
    starved: std::sync::atomic::AtomicBool,
    /// Its host copy was let go for room (`crate::room`): the next one is
    /// made without the top mip if [`mip_droppable`] allows.
    shrink: std::sync::atomic::AtomicBool,
    /// A copy on the card wrote a mip of it: never made small
    /// ([`small_drop_of`], [`copied_into_dropped`]).
    copied: std::sync::atomic::AtomicBool,
    /// `VICTORY_TEXTURE_LEVELS` (`crate::levels`): of the views made of
    /// it since its host copy was last let go, the most detailed level any
    /// shows from ([`view_from_level`]); `u32::MAX` until one is made. Its
    /// next copy starts there ([`levels_drop`]).
    asked_level: std::sync::atomic::AtomicU32,
    /// `VICTORY_TEXTURE_LEVELS`: the title level its host copy starts at
    /// when that copy was cut by the rule alone and may grow
    /// ([`HostTexture::held`]); 0 for any other copy, or none. Written
    /// under `made`'s lock ([`note_held`]).
    held_at: std::sync::atomic::AtomicU32,
    /// `VICTORY_TEXTURE_LEVELS`: in the queue of copies to grow
    /// (`crate::levels::grow_later`), so it is put there once.
    grow_queued: std::sync::atomic::AtomicBool,
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `f` if title texture `resource` is not released (under the table's
/// lock: a texture leaves it before it is freed).
pub(crate) fn while_live(resource: usize, f: impl FnOnce()) {
    let all = textures();
    if all.contains(&resource) {
        f();
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
/// The texture comes with a reference of its own, taken under the table's
/// lock and given back when the guard goes: the title may release it while
/// the copy from it is recorded. One whose last release is under way (its
/// count already 0, its `Drop` waiting for the lock) is not taken.
pub(crate) fn alias_of(this: This) -> Option<object::Kept> {
    #[cfg(feature = "diagnostics")]
    use std::sync::atomic::Ordering::Relaxed;
    let (other, _targets) = alias_found(this)?;
    let kept = object::Kept::take(other, object::release_boxed::<Resource>);
    #[cfg(feature = "diagnostics")]
    if kept.is_none() {
        // Before the reference, the copy read a texture being freed.
        static AT_ZERO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = AT_ZERO.fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(texture = ?other, times = n, "alias source at refcount 0: no copy from it");
        }
    }
    kept
}

/// [`alias_of`]'s search: the target found for `this`, with the table's
/// guard (a texture leaves the table before it is freed), and no
/// reference taken.
fn alias_found(
    this: This,
) -> Option<(This, std::sync::MutexGuard<'static, std::collections::BTreeMap<u64, usize>>)> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same {
        return None;
    }
    Some((other, targets))
}

/// Whether `this` has a target in its memory ([`alias_of`]), without a
/// reference to it: one taken and given back while the caller holds a
/// texture's `made` lock could be the target's last, whose `Drop` takes the
/// textures' table lock, which the sweep holds while it takes `made` locks.
/// (So too under a heap's slots' lock: `crate::show_after`.)
pub(crate) fn aliased(this: This) -> bool {
    alias_found(this).is_some()
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// `VICTORY_TEXTURE_MIP_DROP`: 0 (unset) keeps every mip; 1 makes the host
/// copies of the textures [`mip_droppable`] allows without their top mip;
/// `auto` does so only while the card is tight ([`tight`]) when the copy
/// is made. Also whether copies let go for room come back without their
/// top mip (`crate::room::mips`): not at 0.
pub(crate) fn mip_drop_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TEXTURE_MIP_DROP").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("auto") => 2,
        _ => 0,
    })
}

/// The top mips the host copy of a title texture described by `desc` is
/// made without, now: 1 or 0 ([`mip_drop_mode`]).
///
/// After upstream PR #1296 (VICTORY_TEXTURE_MIP_DROP), reworked for host
/// copies made on first use and let go when idle (`let_go_idle`): the
/// choice is made each time a copy is made, so with `auto` a texture made
/// again once the card has room again gets its top mip back. A copy keeps
/// what it was made with; nothing is made again for it.
fn mip_drop(desc: &ResourceDesc) -> u32 {
    let drop = match mip_drop_mode() {
        1 => true,
        2 => tight(),
        _ => false,
    };
    u32::from(drop && mip_droppable(desc))
}

/// Whether a texture may lose its top mip on the host: one the title fills
/// ([`fills`]) and the host only samples, 2D (arrays and cubes too), one
/// sample, block-compressed (colour data the title samples: textures
/// shaders read texel by texel at coordinates of their own are rarely
/// compressed, and their coordinates would be off by a mip), a power of
/// two of 1,024 or more each way (world textures; screens and artwork are
/// not powers of two), with three mips or more (two stay). A block-
/// compressed texture is not the alias of a target ([`alias_of`] wants
/// one texel a block), so its subresources are copied by no one but its
/// upload.
pub(crate) fn mip_droppable(desc: &ResourceDesc) -> bool {
    const TEXTURE_2D: u32 = 3;
    desc.dimension == TEXTURE_2D
        && fills(desc)
        && desc.sample_count <= 1
        && matches!(desc.format, 70..=84 | 94..=99)
        && desc.width.is_power_of_two()
        && desc.height.is_power_of_two()
        && desc.width >= 1024
        && desc.height >= 1024
        && desc.mip_levels >= 3
}

/// Whether the card is tight for textures: what ours holds (host textures
/// and the copies of title memory in the card's memory) is three quarters
/// of the budget or more (on Linux the launcher's cap).
fn tight() -> bool {
    match crate::host::host().and_then(|h| h.video_memory()) {
        Some([budget, used, ..]) => used.saturating_mul(4) >= budget.saturating_mul(3),
        None => false,
    }
}

/// `VICTORY_TEXTURE_SMALL_PX`: the side a texture picked by index is made
/// at when the card has no room for all of it (512 unless set; 0: none
/// made small, they wait for room as before). How PC engines stream:
/// a texture that does not fit comes in at a lower mip, blurry, never
/// missing; ours waited in its slot, null and black (the faces of the
/// Series S profile, which left them refused for minutes).
pub(crate) fn small_px() -> u64 {
    static PX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PX.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_SMALL_PX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512)
    })
}

/// The top mips a host copy made small ([`small_px`]) of a texture
/// described by `desc` is made without: at least one, until its longer
/// side is at most the small side; 0 for a texture that may not be made
/// so. As [`mip_droppable`] (sampled colour the title fills, 2D, block-
/// compressed, powers of two), but from 256 texels a side, with one mip
/// left at least and blocks of four whole.
fn small_drop(desc: &ResourceDesc) -> u32 {
    const TEXTURE_2D: u32 = 3;
    let px = small_px();
    if px == 0
        || desc.dimension != TEXTURE_2D
        || !fills(desc)
        || desc.sample_count > 1
        || !matches!(desc.format, 70..=84 | 94..=99)
        || !desc.width.is_power_of_two()
        || !desc.height.is_power_of_two()
        || desc.width.max(u64::from(desc.height)) < 256
    {
        return 0;
    }
    let longer = desc.width.max(u64::from(desc.height));
    let wanted = (longer.ilog2().saturating_sub(px.max(1).ilog2())).max(1);
    let shorter = desc.width.min(u64::from(desc.height));
    // Blocks of four whole on the shorter side, and a mip left.
    let most = shorter.ilog2().saturating_sub(2).min(u32::from(desc.mip_levels).saturating_sub(1));
    wanted.min(most)
}

/// The bytes a host copy made small ([`small_drop`]) of a texture
/// described by `desc` takes, about; `None` if it may not be made so.
fn small_bytes(desc: &ResourceDesc) -> Option<u64> {
    let drop = small_drop(desc);
    if drop == 0 {
        return None;
    }
    let mut d = *desc;
    d.width >>= drop;
    d.height >>= drop;
    d.mip_levels -= drop as u16;
    footprint(&d).map(|f| f.size.max(1))
}

/// [`small_bytes`] for a texture placed with the description `desc` (as
/// words).
pub(crate) fn small_bytes_placed(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    small_bytes(&d)
}

/// [`small_bytes`] for title texture `this`, if it has no host copy yet.
pub(crate) fn small_bytes_object(this: This) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if small_drop_of(r) == 0 || r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return None;
    }
    small_bytes(&r.desc)
}

/// [`small_drop`] for title texture `r`: 0 unless it is placed (a texture
/// of the title's streaming pool, filled from title memory). A texture
/// object may be filled by copies on the card, and a copy into a mip the
/// small copy was made without is left out: the per-character overlays
/// the title bakes and compresses that way showed title memory's garbage
/// over faces (run small3, frame 1125; "a copy of a mip the host copy was
/// made without left out" in small1 and small3).
fn small_drop_of(r: &Resource) -> u32 {
    if may_drop(r) { small_drop(&r.desc) } else { 0 }
}

/// Whether the host copy of title texture `r` may be made without top
/// mips ([`mip_drop`], [`small_drop`], a copy let go for room): a placed
/// texture (the title's streaming pool, filled from title memory) no copy
/// on the card has written. A texture object may be filled by such copies,
/// and one into a mip the host copy lacks is left out: run small4 left out
/// 164 copies into texture objects made without their top mip by the mip
/// drop alone, and a waitress's face showed dark red where they lacked.
/// `VICTORY_MIP_DROP_OBJECTS=1`: texture objects too, as before.
fn may_drop(r: &Resource) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static OBJECTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let objects = *OBJECTS.get_or_init(|| std::env::var_os("VICTORY_MIP_DROP_OBJECTS").is_some_and(|v| v == "1"));
    !r.host.copied.load(Relaxed) && (objects || r.host.placed.load(Relaxed))
}

/// A copy on the card wrote mip `sub` of title texture `this`, whose host
/// copy lacks it (it was left out): its next copy is made whole. Whether
/// it is placed, for the log.
pub(crate) fn copied_into_dropped(this: This) -> bool {
    let r = resource(this);
    // `VICTORY_TEXTURE_LEVELS`: a copy the rule cut (`crate::levels`).
    if r.host.held_at.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        crate::levels::COPIES_LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    r.host.copied.store(true, std::sync::atomic::Ordering::Relaxed);
    r.host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// Host copies made on this thread now are made small ([`making_small`]).
    static SMALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Host copies made on this thread now lack at least so many top mips
    /// ([`making_without`]).
    static WITHOUT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `VICTORY_TEXTURE_PARTIAL_MIPS=1` (off unless set): a placed texture
/// whose top mips' memory is not mapped yet (a texture streaming in: its
/// small mips lie first in its memory and arrive first) gets its first
/// host copy made without those mips ([`making_without`]), blurry where
/// it was black: a whole copy uploads the pages not there as zeros, and a
/// face seen close samples them. Once all its memory is mapped the pass
/// makes the copy whole again (`HostHeap::upgrade_start`).
pub(crate) fn partial_mips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_PARTIAL_MIPS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "textures picked by index: a placed texture streaming in is made without the top mips not mapped yet, and \
                 whole once they are (VICTORY_TEXTURE_PARTIAL_MIPS)"
            );
        }
        on
    })
}

/// Runs `f` with the host copies it makes made without at least `mips`
/// top mips (as far as [`partial_cap`] allows; 0: as without).
pub(crate) fn making_without<T>(mips: u32, f: impl FnOnce() -> T) -> T {
    WITHOUT.with(|w| w.set(mips));
    let out = f();
    WITHOUT.with(|w| w.set(0));
    out
}

/// Since the start: host copies made without top mips not mapped
/// ([`making_without`]), and copies of placed textures whose top mips were
/// not mapped that were made whole all the same (it could not be dropped).
pub(crate) static PARTIAL_MADE: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The most top mips a copy of a texture described by `desc` may be made
/// without for want of their memory: as [`small_drop`] allows (sampled
/// colour the title fills, 2D, block-compressed, powers of two, blocks of
/// four whole on the shorter side, a mip left), from any size. 0: none.
fn partial_cap(desc: &ResourceDesc) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if desc.dimension != TEXTURE_2D
        || !fills(desc)
        || desc.sample_count > 1
        || desc.depth_or_array_size > 1
        || !matches!(desc.format, 70..=84 | 94..=99)
        || !desc.width.is_power_of_two()
        || !desc.height.is_power_of_two()
    {
        return 0;
    }
    let shorter = desc.width.min(u64::from(desc.height));
    shorter.ilog2().saturating_sub(2).min(u32::from(desc.mip_levels).saturating_sub(1))
}

/// `VICTORY_TEXTURE_LEVELS` (`crate::levels`): the title level the host
/// copy of placed texture `this` (`r`) is made from, for the most detailed
/// level its views asked for ([`view_from_level`]); the bytes of title
/// memory past what that level and the smaller ones take (not read); and
/// the bytes of title memory between level `other` (what the copy starts at
/// without the rule) and that level, about the VRAM the rule does not make.
/// (0, 0, 0) with the rule off, nothing asked, or for a texture whose copy
/// keeps every level: one no copy on the card wrote ([`may_drop`]), not the
/// alias of a texture the host writes ([`aliased`], whose copies go level by
/// level), not in an XOR mode, of the shape [`levels_base`] takes.
fn levels_drop(r: &Resource, this: This, other: u32) -> (u32, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::levels::on() || !r.host.placed.load(Relaxed) || !may_drop(r) {
        return (0, 0, 0);
    }
    let asked = r.host.asked_level.load(Relaxed);
    if asked == u32::MAX {
        return (0, 0, 0);
    }
    let base = levels_base(&r.desc, asked);
    if base == 0 {
        return (0, 0, 0);
    }
    let Some(texture) = texture_layout(&r.desc) else { return (0, 0, 0) };
    let Some(plane) = texture.planes.first() else { return (0, 0, 0) };
    // No reference to the target taken: the caller may hold `made`.
    if plane.layout.desc.swizzle.xor() || aliased(this) {
        return (0, 0, 0);
    }
    let held = plane.layout.held_bytes(base);
    let saved = if base > other { plane.layout.held_bytes(other).saturating_sub(held) } else { 0 };
    (base, plane.layout.size.saturating_sub(held), saved)
}

/// [`crate::levels::base`] for a texture described by `desc` and views
/// from level `first` on: 0 unless it is 2D of one slice and one sample,
/// filled by the title ([`fills`]), with two levels or more.
fn levels_base(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || desc.dimension != TEXTURE_2D
        || !fills(desc)
        || desc.sample_count > 1
        || desc.depth_or_array_size != 1
        || desc.mip_levels < 2
    {
        return 0;
    }
    let Some((_, block)) = element(desc.format) else { return 0 };
    crate::levels::base(desc.width, desc.height, u32::from(desc.mip_levels), block as u32, first)
}

/// `VICTORY_TEXTURE_LEVELS`: whether a copy starting at title level
/// `levels` for its views (`crate::levels`) was cut by that alone and may
/// grow: above the level it would start at without the rule (`other`: the
/// mip drop, a let go for room, room, memory not mapped), and not cut for
/// room or memory not mapped at all (`for_room`), whose copies grow, if at
/// all, within the room under the line. Pure, for testing.
fn cut_alone(levels: u32, other: u32, for_room: bool) -> bool {
    levels > other && !for_room
}

/// `VICTORY_TEXTURE_LEVELS`: the title level a copy grown now starts at:
/// the mip drop's (`floor`) or the one its views ask (`base`), the higher
/// ([`whole_copy`]). Pure, for testing.
fn grown_level(floor: u32, base: u32) -> u32 {
    floor.max(base)
}

/// `VICTORY_TEXTURE_LEVELS`: under `made`'s lock, `host` is now title
/// texture `this`'s host copy, or (`None`) it has none: [`Hosted::held_at`]
/// says from which level a copy cut by the rule alone starts. A view of a
/// more detailed level asked meanwhile, which saw the old mark, queues the
/// growth here (both sides read what the other wrote, in one order).
fn note_held(r: &Resource, this: This, host: Option<&HostTexture>) {
    if crate::levels::on() {
        mark_held(r, this, host.map(|h| if h.held { h.dropped } else { 0 }));
    }
}

/// [`note_held`] with the copy's level (0: not cut by the rule alone;
/// `None`: no copy), the rule taken as on.
fn mark_held(r: &Resource, this: This, copy: Option<u32>) {
    use std::sync::atomic::Ordering::SeqCst;
    let at = copy.unwrap_or(0);
    r.host.held_at.store(at, SeqCst);
    if copy.is_none() {
        // Its next copy starts where its views ask then.
        r.host.asked_level.store(u32::MAX, SeqCst);
    }
    if at > 0 && r.host.asked_level.load(SeqCst) < at {
        queue_growth(r, this);
    }
}

/// Puts title texture `this` in the queue of copies to grow, once.
fn queue_growth(r: &Resource, this: This) {
    if !r.host.grow_queued.swap(true, std::sync::atomic::Ordering::SeqCst) {
        crate::levels::grow_later(this as usize);
    }
}

/// `VICTORY_TEXTURE_LEVELS`: a view of title texture `this` from level
/// `first` on is made: the most detailed level asked is what its next host
/// copy is made from ([`levels_drop`]). A copy the rule cut above `first`
/// is queued to grow ([`crate::levels::grow_later`], [`held_copy`]), by
/// every such view until the pass takes it: an ask is never lost. Called
/// for every view the host converts
/// (`crate::descriptor::host::placed_texture`): two atomics unless the
/// copy lacks the level.
pub(crate) fn view_from_level(this: This, first: u32) {
    if this.is_null() || !crate::levels::on() {
        return;
    }
    asked_from(resource(this), this, first);
}

/// [`view_from_level`], the rule taken as on.
fn asked_from(r: &Resource, this: This, first: u32) {
    use std::sync::atomic::Ordering::SeqCst;
    r.host.asked_level.fetch_min(first, SeqCst);
    // A copy cut at `held_at` holds every level from there; the level a
    // copy for `first` starts at is never above `first`
    // ([`crate::levels::base`]).
    if first >= r.host.held_at.load(SeqCst) {
        return;
    }
    queue_growth(r, this);
}

/// `VICTORY_TEXTURE_LEVELS`: the pass took title texture `this` out of the
/// queue of copies to grow; a view that asks from now on queues it again.
pub(crate) fn growth_taken(this: This) {
    if !this.is_null() {
        resource(this).host.grow_queued.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// `VICTORY_TEXTURE_LEVELS`: title texture `this`, taken out of the queue,
/// goes back for the next pass: whether the caller puts it back (false: a
/// view queued it meanwhile).
pub(crate) fn growth_back(this: This) -> bool {
    !this.is_null() && !resource(this).host.grow_queued.swap(true, std::sync::atomic::Ordering::SeqCst)
}

/// `VICTORY_TEXTURE_LEVELS`: the level title texture `this`'s host copy
/// starts at if the rule alone cut it ([`Hosted::held_at`]), else 0.
pub(crate) fn held_level(this: This) -> u32 {
    if this.is_null() {
        return 0;
    }
    resource(this).host.held_at.load(std::sync::atomic::Ordering::Relaxed)
}

/// `VICTORY_TEXTURE_LEVELS`: if title texture `this` has a host copy the
/// rule cut above the level a copy made now would start at ([`whole_copy`]:
/// the mip drop's level or the one its views ask, the higher), which may
/// grow (a texture the title fills, the host wrote nothing into, no twin):
/// its host texture (by address, to tell it in the heap's slots) and the
/// bytes of the texture in title memory (more than the grown copy takes).
/// A copy that may never grow (the host wrote it, a twin) loses its mark.
/// Not a use.
pub(crate) fn held_copy(this: This) -> Option<(usize, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let bytes = footprint(&r.desc)?.size;
    let asked = r.host.asked_level.load(Relaxed);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let (host, twin) = made.as_ref()?;
    if twin.is_some() || crate::texture::host_wrote(this as usize) {
        // shortcut: with `VICTORY_GPU_FILLED` a copy the title writes again
        // stops being GPU-filled, and would grow again; it does not.
        r.host.held_at.store(0, Relaxed);
        return None;
    }
    let target = if asked == u32::MAX || !may_drop(r) { 0 } else { grown_level(mip_drop(&r.desc), levels_base(&r.desc, asked)) };
    (host.held && host.filled && crate::levels::grows(host.dropped, target))
        .then(|| (host.texture.as_raw() as usize, bytes))
}

/// How many of the top mips of the texture placed at `address` with the
/// description words `desc` have memory not all mapped, counted from mip
/// 0 down to the first that is all there (a texture of one slice, mips
/// outside the tail only); 0 for any other.
pub(crate) fn unmapped_top_mips(address: u64, desc: &[u32; 14]) -> u32 {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if partial_cap(&d) == 0 {
        return 0;
    }
    let Some(texture) = texture_layout(&d) else { return 0 };
    let Some(plane) = texture.planes.first() else { return 0 };
    let layout = &plane.layout;
    if layout.slices != 1 {
        return 0;
    }
    let ends = mip_ends(layout.mips.iter().map(|m| m.offset), layout.first_tail_mip as usize, layout.slice_size);
    let mut missing = 0;
    for (k, (start, end)) in ends.into_iter().enumerate() {
        let len = end.saturating_sub(start);
        if len == 0 || crate::texture::mapped_bytes((address + start) as *const u8, len as usize) >= len {
            break;
        }
        missing = k as u32 + 1;
    }
    missing
}

/// The byte ranges in a slice of the mips before `tail` (the first mip in
/// the tail), from their `offsets`: each ends where the one before it (the
/// larger, laid out after it) starts, mip 0 at `slice_size`. Stops at the
/// first whose offset does not fall below the one before it. Pure, for
/// testing.
fn mip_ends(offsets: impl Iterator<Item = u64>, tail: usize, slice_size: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut end = slice_size;
    for offset in offsets.take(tail) {
        if offset >= end {
            break;
        }
        out.push((offset, end));
        end = offset;
    }
    out
}

/// Runs `f` with the host copies it makes made small ([`small_drop`]); a
/// texture that may not be made so gets none (it waits for room).
pub(crate) fn making_small<T>(f: impl FnOnce() -> T) -> T {
    SMALL.with(|s| s.set(true));
    let out = f();
    SMALL.with(|s| s.set(false));
    out
}

/// Host copies made small ([`making_small`]) and their bytes.
pub(crate) static SMALL_MADE: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The top mips a host texture of width `host_width` lacks against the
/// title's description `title` ([`mip_drop`]): how many times the width
/// was halved.
pub(crate) fn dropped_mips(title: &ResourceDesc, host_width: u64) -> u32 {
    if host_width == 0 || title.width <= host_width {
        return 0;
    }
    (title.width / host_width).trailing_zeros()
}

/// Title subresource `sub` of a texture with `mips` mips per slice, on a
/// host copy without its top `dropped` mips: the host's subresource, or
/// `None` for a mip the host copy does not have.
pub(crate) fn host_subresource(sub: u32, mips: u32, dropped: u32) -> Option<u32> {
    if dropped == 0 || mips == 0 {
        return Some(sub);
    }
    let (slice, mip) = (sub / mips, sub % mips);
    let kept = mips.checked_sub(dropped).filter(|&k| k > 0)?;
    (mip >= dropped).then(|| slice * kept + mip - dropped)
}

/// Since the start: host copies made without their top mip, and the bytes
/// of title memory over those of the copies (what it saved, roughly).
pub(crate) static MIPS_DROPPED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Only a texture filled from title memory loses mips ([`may_drop`]).
        let own = || if may_drop(r) { mip_drop(&r.desc) } else { 0 };
        #[cfg(feature = "diagnostics")]
        let drop = crate::replay::replaying().then(|| replay_drop(this)).flatten().unwrap_or_else(own);
        #[cfg(not(feature = "diagnostics"))]
        let drop = own();
        // Let go for room: back without its top mip (`crate::room::mips`),
        // not where every mip is kept (`VICTORY_TEXTURE_MIP_DROP` unset or 0).
        let shrink =
            r.host.shrink.load(Relaxed) && mip_drop_mode() != 0 && mip_droppable(&r.desc) && may_drop(r);
        let drop = if shrink { drop.max(1) } else { drop };
        // Made small for want of room ([`making_small`]); none if it may
        // not be.
        let small = SMALL.with(std::cell::Cell::get).then(|| small_drop_of(r));
        if small == Some(0) {
            return None;
        }
        let drop = drop.max(small.unwrap_or(0));
        // Top mips whose memory is not mapped yet ([`making_without`]).
        let without = WITHOUT.with(std::cell::Cell::get);
        let partial = if without > 0 && may_drop(r) { without.min(partial_cap(&r.desc)) } else { 0 };
        if without > 0 && partial == 0 {
            PARTIAL_MADE[1].fetch_add(1, Relaxed);
        }
        let drop = drop.max(partial);
        // From the first level its views show (`crate::levels`). A copy
        // this cut alone may grow later: not one cut for room (small, let
        // go for room) or for memory not mapped, which grow, if at all, by
        // their own rules within the room under the line.
        let (levels, not_read, saved) = levels_drop(r, this, drop);
        let held = cut_alone(levels, drop, small.is_some() || partial > 0 || shrink);
        let drop = drop.max(levels);
        let texture = match host_texture(&r.desc, drop, r.host.state, clear) {
            Ok(texture) => {
                if shrink {
                    r.host.shrink.store(false, Relaxed);
                }
                if small.is_some() {
                    SMALL_MADE[0].fetch_add(1, Relaxed);
                    SMALL_MADE[1].fetch_add(small_bytes(&r.desc).unwrap_or(0), Relaxed);
                }
                texture
            }
            // At the cap: none now, and asked for again at the next use.
            Err(true) => {
                if !r.host.starved.swap(true, Relaxed) {
                    crate::vram::starved(footprint(&r.desc).map_or(0, |info| info.size));
                }
                return None;
            }
            Err(false) => {
                r.host.refused.store(true, Relaxed);
                return None;
            }
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let origin = match r.backing {
            Backing::Committed(_) => crate::vram::Origin::Committed,
            Backing::Placed { .. } => crate::vram::Origin::Placed,
            Backing::Address(_) => crate::vram::Origin::Address,
        };
        let span = matches!(r.backing, Backing::Address(_)).then(|| {
            let at = r.data() as u64;
            (at, at + footprint(&r.desc).map_or(0, |info| info.size))
        });
        let mut host = HostTexture::new(texture, state, origin, span);
        host.filled = fills(&r.desc);
        host.dropped = drop;
        host.small = small.is_some() || partial > 0;
        host.partial = partial > 0;
        host.held = held;
        if levels > 0 && levels == drop {
            use crate::levels::MADE;
            MADE[0].fetch_add(1, Relaxed);
            MADE[1].fetch_add(not_read, Relaxed);
            MADE[2].fetch_add(saved, Relaxed);
        }
        if partial > 0 {
            PARTIAL_MADE[0].fetch_add(1, Relaxed);
        }
        if drop > 0 {
            MIPS_DROPPED[0].fetch_add(1, Relaxed);
            MIPS_DROPPED[1].fetch_add(footprint(&r.desc).map_or(0, |f| f.size).saturating_sub(host.bytes), Relaxed);
        }
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
            // How long after its let go (`crate::keep`).
            crate::keep::made_again(this as usize, host.bytes);
        }
        KINDS[6].fetch_add(1, Relaxed);
        note_held(r, this, Some(&host));
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    r.host.used.store(crate::host::moment(), Relaxed);
    if make && let Some((host, _)) = made.as_ref() {
        host.counted.touch();
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// The resource of the texture of a view placed at `address` with
/// description words `desc`, if one was made ([`texture_at`] makes it).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_resource(address: u64, desc: &[u32; 14]) -> Option<This> {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)).map(|&r| r as This)
}

/// For a trace (`crate::slot_trace`), without counting as a use: title
/// texture `this`'s memory (address, bytes), whether the title fills it,
/// and its host copy's width, height, format and dropped mips if made.
#[cfg(feature = "diagnostics")]
pub(crate) fn trace_texture(this: This) -> Option<((u64, u64), bool, Option<(u64, u32, i32, u32)>)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let span = (r.data() as u64, footprint(&r.desc).map_or(0, |f| f.size));
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let copy = made.as_ref().map(|(h, _)| {
        // SAFETY: a plain query on a live texture.
        let d = unsafe { h.texture.GetDesc() };
        (d.Width, d.Height, d.Format.0, h.dropped)
    });
    Some((span, fills(&r.desc), copy))
}

/// Top mips a replay makes host copies of title textures without, by
/// resource: as the run did, where its capture says (a snapshot of a
/// texture whose copy the run made without its top mip, while the card was
/// tight with `VICTORY_TEXTURE_MIP_DROP=auto`; the replay's card is not).
#[cfg(feature = "diagnostics")]
static REPLAY_DROPS: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> = std::sync::Mutex::new(None);

/// A replay: `this`'s host copy is made without its top `drop` mips.
#[cfg(feature = "diagnostics")]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn replay_mip_drop(this: This, drop: u32) {
    let mut drops = REPLAY_DROPS.lock().unwrap_or_else(|e| e.into_inner());
    drops.get_or_insert_with(Default::default).insert(this as usize, drop);
}

#[cfg(feature = "diagnostics")]
fn replay_drop(this: This) -> Option<u32> {
    let drops = REPLAY_DROPS.lock().unwrap_or_else(|e| e.into_inner());
    let drop = *drops.as_ref()?.get(&(this as usize))?;
    let desc = &resource(this).desc;
    // Only what the title's description allows (two mips stay).
    (drop == 0 || (desc.mip_levels as u32) > drop + 1).then_some(drop)
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to `FLOOR` bytes of them, beyond that while the card's memory in use
/// by this process is under nine tenths of the budget the system gives it
/// ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB` sets a
/// limit on those copies' bytes instead). Past the budget the system moves
/// the card's memory into the PC's, which ended runs 20 and 24.
///
/// As bytes: those under that line (more than 0: room) and those over it,
/// for making room (`crate::room`), with the card's use the line was
/// measured by. (It was a yes or no, `room`.)
pub(crate) fn room_balance() -> Balance {
    use std::sync::atomic::Ordering::Relaxed;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    let filled = KINDS[1].load(Relaxed);
    // The card is asked only where the line is by its use.
    let memory = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, used, ..]| (budget, used));
    // `crate::guards` (`VICTORY_TARGET_RESERVE_MB`, `VICTORY_ROOM_MARGIN_MB`;
    // unset, the line, the use and the floor as they are given).
    balance_of(limit, filled, memory, room_percent, crate::guards::queue_line, crate::guards::floor_within)
}

/// [`room_balance`]'s arithmetic: `limit` the bytes `VICTORY_TEXTURE_BUDGET_MB`
/// sets, `filled` those of the host copies of textures the title fills,
/// `memory` the card's budget and use (asked without a limit only),
/// `percent` the line's share of the budget. `line_of` (budget, line, used)
/// and `floor_of` (floor, budget, used) are the memory guards'
/// (`crate::guards::queue_line`, `floor_within`): room kept for textures the
/// host writes that are not made yet counts as used, the line stops a
/// margin under the budget, and so does the floor; with no guard on they
/// give back the line and the use, and the floor. The use the driver tells
/// is passed on as it is. Pure, for testing.
fn balance_of(
    limit: Option<u64>,
    filled: u64,
    memory: impl FnOnce() -> Option<(u64, u64)>,
    percent: impl FnOnce() -> u64,
    line_of: impl FnOnce(u64, u64, u64) -> (u64, u64),
    floor_of: impl FnOnce(u64, u64, u64) -> u64,
) -> Balance {
    const FLOOR: u64 = 2 << 30;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    let balance = |line: u64, at: u64, used: Option<u64>| Balance {
        left: line.saturating_sub(at),
        over: at.saturating_sub(line),
        used,
        filled,
    };
    if let Some(limit) = limit {
        return balance(limit, filled, None);
    }
    let memory = memory();
    let video = match memory {
        Some((budget, used)) => {
            let (line, at) = line_of(budget, budget / 100 * percent(), used);
            balance(line, at, Some(used))
        }
        None => balance(WITHOUT_BUDGET, filled, None),
    };
    if filled < FLOOR {
        // Always up to the floor, whatever the card holds (with
        // `VICTORY_ROOM_MARGIN_MB`: while that margin stays under the
        // budget).
        let floor = match memory {
            Some((budget, used)) => floor_of(FLOOR - filled, budget, used),
            None => FLOOR - filled,
        };
        return Balance { left: video.left.max(floor), over: 0, ..video };
    }
    video
}

/// What [`room_balance`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Balance {
    /// Bytes under the line: more than 0, room.
    pub(crate) left: u64,
    /// Bytes over it.
    pub(crate) over: u64,
    /// The card's use as the driver tells it, if the line is by that.
    pub(crate) used: Option<u64>,
    /// The bytes of the host copies of textures the title fills.
    pub(crate) filled: u64,
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room_balance`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, unpadded(desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    let mut copies: Vec<(usize, ResourceDesc, u64)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push((r.data() as usize, r.desc, host.bytes)),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        for &(memory, desc, bytes) in &copies {
            c[0] += 1;
            c[1] += bytes;
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// What a host copy must have gone unasked for to be let go by
/// [`let_go_idle`]: milliseconds by the card's use
/// (`crate::host::vram_idle_ms`, 1 s at 85 percent of the budget and
/// over) and 4 frames, both.
pub(crate) fn sweep_idle() -> (u64, u64) {
    const IDLE_FRAMES: u64 = 4;
    (crate::host::vram_idle_ms(crate::host::host().and_then(|h| h.video_memory())), IDLE_FRAMES)
}

/// At the last [`let_go_idle`]: host copies of textures the title fills,
/// held by no list and unasked for within [`sweep_idle`], that stayed only
/// because something else names their host texture (a descriptor slot that
/// shows it, or a retired object until a submission ends), and their bytes.
pub(crate) static HELD_IDLE: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it within [`sweep_idle`].
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    let started = std::time::Instant::now();
    let (idle_ms, idle_frames) = sweep_idle();
    // `VICTORY_TEXTURE_KEEP` (`crate::keep`): idle copies stay longer while
    // there is room; past its line only the longest idle go, up to the
    // bytes that bring the card's use down (`limit`).
    let keep = crate::keep::on().then(|| crate::keep::rule(crate::host::host().and_then(|h| h.video_memory())));
    let go_ms = keep.map_or(idle_ms, |rule| rule.idle_ms);
    let limit = keep.and_then(|rule| rule.most);
    let why = match keep {
        None => crate::keep::AGE,
        Some(rule) if rule.most.is_some() => crate::keep::BUDGET,
        Some(_) => crate::keep::KEPT,
    };
    // Copies that may go under `limit`: when last asked for, and where.
    let mut oldest: Vec<(u64, usize)> = Vec::new();
    // Idle copies today's rule lets go that the keep rule holds, and
    // where, for room ([`let_go_kept`]).
    let (mut kept_now, mut kept_now_bytes) = (0u64, 0u64);
    let mut kept_list: Vec<(u64, usize)> = Vec::new();
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    // Copies that would have gone but for something naming their host
    // texture (a slot that shows it, a retired object): [`HELD_IDLE`].
    let (mut held, mut held_bytes) = (0u64, 0u64);
    // With `VICTORY_GPU_FILLED`: GPU-filled copies that would have gone.
    let filled = crate::filled::on();
    let (mut kept, mut kept_bytes) = (0u64, 0u64);
    let all = textures();
    // A copy taken out: counted, noted (`crate::keep`) and retired.
    let mut gone_now = |r: &Resource, at: usize, host: std::sync::Arc<HostTexture>, why: usize| {
        r.host.gone.store(true, Relaxed);
        KINDS[2].fetch_add(1, Relaxed);
        KINDS[3].fetch_add(host.bytes, Relaxed);
        crate::keep::let_go(at, host.bytes, why);
        went += 1;
        bytes += host.bytes;
        if first.is_none() {
            first = Some(at);
        }
        let freed = host.bytes;
        crate::host::retire(host);
        freed
    };
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || crate::texture::host_wrote(at) {
            // Its contents are what a copy on the GPU wrote: they cannot be
            // made again from title memory.
            if filled && fills(&r.desc) {
                let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((host, _)) = made.as_ref()
                    && crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, idle_frames)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
                {
                    kept += 1;
                    kept_bytes += host.bytes;
                }
            }
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let used = r.host.used.load(Relaxed);
            let unheld = made.as_ref().is_some_and(|(host, _)| {
                if std::sync::Arc::strong_count(host) != 1
                    || !crate::host::long_ago(used, go_ms.min(idle_ms), idle_frames)
                {
                    return false;
                }
                if crate::host::references(&host.texture) == 1 {
                    return true;
                }
                if crate::host::long_ago(used, go_ms, idle_frames) {
                    held += 1;
                    held_bytes += host.bytes;
                }
                false
            });
            let idle = unheld && crate::host::long_ago(used, go_ms, idle_frames);
            if idle && limit.is_some() {
                // Oldest first, after the walk.
                oldest.push((used, at));
                None
            } else if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded"). Its
                // next copy is made from what its views ask then.
                crate::texture::unstage(at as This);
                note_held(r, at as This, None);
                made.take()
            } else {
                if unheld && keep.is_some() {
                    kept_now += 1;
                    kept_now_bytes += made.as_ref().map_or(0, |(host, _)| host.bytes);
                    kept_list.push((used, at));
                }
                None
            }
        };
        if let Some((host, _)) = gone {
            gone_now(r, at, host, why);
        }
    }
    if let Some(most) = limit {
        // The longest idle first, until enough bytes went; each looked at
        // again under its lock (asked for meanwhile, it stays).
        oldest.sort_unstable();
        let mut freed = 0u64;
        for (_, at) in oldest {
            // SAFETY: as above; the table's lock is still held.
            let r = unsafe { &*(at as *const Resource) };
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let Some(bytes) = made.as_ref().map(|(host, _)| host.bytes) else { continue };
            let still = made.as_ref().is_some_and(|(host, _)| {
                std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
                    && crate::host::long_ago(r.host.used.load(Relaxed), go_ms, idle_frames)
            });
            if freed >= most || !still {
                if still {
                    kept_now += 1;
                    kept_now_bytes += bytes;
                    kept_list.push((r.host.used.load(Relaxed), at));
                }
                continue;
            }
            crate::texture::unstage(at as This);
            let Some((host, _)) = made.take() else { continue };
            note_held(r, at as This, None);
            drop(made);
            freed += gone_now(r, at, host, why);
        }
    }
    if keep.is_some() {
        crate::keep::KEPT_NOW[0].store(kept_now, Relaxed);
        crate::keep::KEPT_NOW[1].store(kept_now_bytes, Relaxed);
        // The longest idle first; under the table's lock, as
        // [`let_go_kept`] reads it.
        kept_list.sort_unstable();
        *KEPT_COPIES.lock().unwrap_or_else(|e| e.into_inner()) = kept_list;
    }
    if filled {
        crate::filled::KEPT[0].store(kept, Relaxed);
        crate::filled::KEPT[1].store(kept_bytes, Relaxed);
    }
    HELD_IDLE[0].store(held, Relaxed);
    HELD_IDLE[1].store(held_bytes, Relaxed);
    drop(all);
    crate::keep::swept(started.elapsed().as_micros() as u64);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// `VICTORY_TEXTURE_KEEP` (`crate::keep`): the copies the keep rule held at
/// the last sweep ([`let_go_idle`]), the longest idle first: when last
/// asked for (`crate::host::moment`), and the title texture. Written and
/// read under the textures' table lock.
static KEPT_COPIES: std::sync::Mutex<Vec<(u64, usize)>> = std::sync::Mutex::new(Vec::new());

/// `VICTORY_TEXTURE_KEEP` (`crate::keep`): room for the textures picked by
/// index from the copies the keep rule holds, as the last sweep listed them
/// ([`KEPT_COPIES`]; no walk of every texture here, on the thread that
/// records the title's list): those no list and no slot holds still, idle
/// `crate::keep::FULLER_GO_MS` and 4 frames, the longest idle first, until
/// `wanted` bytes went. Their bytes count as room made until freed
/// (`crate::room::Freeing`), as a let go for room's do. Returns the bytes
/// let go (counted in `crate::keep::ROOM_KEPT`, with the times they were
/// fewer than asked). At most four times a second.
pub(crate) fn let_go_kept(wanted: u64) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    const IDLE_FRAMES: u64 = 4;
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if wanted == 0 || (last != 0 && now < last + 250) || LAST.compare_exchange(last, now.max(1), Relaxed, Relaxed).is_err() {
        return 0;
    }
    let started = std::time::Instant::now();
    let all = textures();
    let mut list = KEPT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut freed = 0u64;
    let mut looked = 0;
    for &(_, at) in list.iter() {
        if freed >= wanted {
            break;
        }
        looked += 1;
        // Released since the sweep.
        if !all.contains(&at) {
            continue;
        }
        // SAFETY: in the table, under its lock (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        if crate::texture::host_wrote(at) {
            continue;
        }
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let still = made.as_ref().is_some_and(|(host, _)| {
            std::sync::Arc::strong_count(host) == 1
                && crate::host::references(&host.texture) == 1
                && crate::host::long_ago(r.host.used.load(Relaxed), crate::keep::FULLER_GO_MS, IDLE_FRAMES)
        });
        if !still {
            continue;
        }
        // Under the lock, as in `let_go_idle`.
        crate::texture::unstage(at as This);
        let Some((host, _)) = made.take() else { continue };
        r.host.gone.store(true, Relaxed);
        note_held(r, at as This, None);
        drop(made);
        KINDS[2].fetch_add(1, Relaxed);
        KINDS[3].fetch_add(host.bytes, Relaxed);
        crate::keep::let_go(at, host.bytes, crate::keep::ROOM);
        let bytes = host.bytes;
        freed += bytes;
        // The copy first, then what tells its bytes freed.
        crate::host::retire((host, crate::room::Freeing::new(bytes)));
    }
    // Those looked at went, or are asked for again, or gone: the next
    // sweep lists them anew.
    list.drain(..looked);
    drop(list);
    drop(all);
    use crate::keep::ROOM_KEPT;
    ROOM_KEPT[0].fetch_add(1, Relaxed);
    ROOM_KEPT[1].fetch_add(freed, Relaxed);
    if freed < wanted {
        ROOM_KEPT[2].fetch_add(1, Relaxed);
    }
    ROOM_KEPT[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    freed
}

/// A host copy that might be let go for room (`crate::room`): its title
/// texture, its host texture (by address, to tell it in the heap's slots),
/// its bytes, when it was last asked for (`crate::host::moment`), and the
/// references to its host texture when it was found (the copy's own and
/// any slot's, list's or retired object's).
pub(crate) struct RoomCopy {
    pub(crate) resource: usize,
    pub(crate) texture: usize,
    pub(crate) bytes: u64,
    pub(crate) used: u64,
    pub(crate) references: u32,
}

/// The host copies [`let_go_for_room`] may take: of textures the title
/// fills and the host never wrote, held by no list (their host copy only
/// by the title texture), with no twin, not asked for within `idle_ms`
/// milliseconds and `idle_frames` frames. Which slots and lists name their
/// host textures is the caller's to find.
pub(crate) fn room_copies(idle_ms: u64, idle_frames: u64) -> Vec<RoomCopy> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    let mut copies = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || crate::texture::host_wrote(at) {
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, None)) = made.as_ref() else {
            continue;
        };
        let used = r.host.used.load(Relaxed);
        if std::sync::Arc::strong_count(host) == 1 && crate::host::long_ago(used, idle_ms, idle_frames) {
            copies.push(RoomCopy {
                resource: at,
                texture: host.texture.as_raw() as usize,
                bytes: host.bytes,
                used,
                references: crate::host::references(&host.texture),
            });
        }
    }
    copies
}

/// Lets go of the host copy of title texture `resource` for room
/// (`crate::room`), if it is still the host texture `texture`, no list
/// holds it, nothing asked for it within `idle_ms` milliseconds and
/// `idle_frames` frames, and its host texture is named by nothing but the
/// copy and the `slots` references of the heap's slots that show it (the
/// caller makes them null between a look with `take` false, which lets go
/// of nothing, and the one that takes it: their references may stay until
/// a running submission ends). As [`let_go_idle`] does: the copy is
/// retired, so a submission running now may still read it, and the next
/// use makes it again from title memory. Its bytes, and whether it comes
/// back without its top mip (`mips`, and [`mip_droppable`] allows).
pub(crate) fn let_go_for_room(
    resource: usize,
    texture: usize,
    slots: u32,
    idle: (u64, u64),
    mips: bool,
    take: bool,
) -> Option<(u64, bool)> {
    let (idle_ms, idle_frames) = idle;
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    let all = textures();
    // Not released meanwhile (a texture leaves the table before it is
    // freed, under this lock).
    if !all.contains(&resource) {
        return None;
    }
    // SAFETY: in the table, under its lock.
    let r = unsafe { &*(resource as *const Resource) };
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let fit = made.as_ref().is_some_and(|(host, twin)| {
        twin.is_none()
            && host.texture.as_raw() as usize == texture
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, idle_frames)
            && crate::host::references(&host.texture) <= 1 + slots
    });
    if !fit {
        return None;
    }
    if crate::texture::host_wrote(resource) {
        // `VICTORY_GPU_FILLED`: became GPU-filled since it was chosen.
        if crate::filled::on() {
            crate::filled::count(crate::filled::REFUSED, 1);
        }
        return None;
    }
    if !take {
        return made.as_ref().map(|(host, _)| (host.bytes, false));
    }
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(resource as This);
    let (host, _) = made.take()?;
    note_held(r, resource as This, None);
    drop(made);
    let shrink = mips && host.dropped == 0 && mip_droppable(&r.desc);
    if shrink {
        r.host.shrink.store(true, Relaxed);
    }
    r.host.gone.store(true, Relaxed);
    crate::keep::let_go(resource, host.bytes, crate::keep::ROOM);
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(host.bytes, Relaxed);
    let bytes = host.bytes;
    // The copy first, then what tells its bytes freed.
    crate::host::retire((host, crate::room::Freeing::new(bytes)));
    Some((bytes, shrink))
}

/// Texture feedback's upgrade (`crate::feedback::seen_upgrade`): if title
/// texture `this` has a host copy made small ([`making_small`]) that may be
/// made whole (a texture the title fills, of which the host wrote nothing,
/// with no twin), its host texture (by address, to tell it in the heap's
/// slots) and the bytes of the texture in title memory (about what a whole
/// copy takes). Not a use.
pub(crate) fn small_copy(this: This) -> Option<(usize, u64)> {
    small_copy_if(this, false)
}

/// [`small_copy`] of a copy made without top mips not mapped then
/// ([`HostTexture::partial`]) only.
pub(crate) fn partial_copy(this: This) -> Option<(usize, u64)> {
    small_copy_if(this, true)
}

fn small_copy_if(this: This, partial: bool) -> Option<(usize, u64)> {
    use windows::core::Interface;
    if this.is_null() || crate::texture::host_wrote(this as usize) {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !may_drop(r) {
        return None;
    }
    let bytes = footprint(&r.desc)?.size;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let (host, twin) = made.as_ref()?;
    (twin.is_none() && host.small && host.filled && (host.partial || !partial))
        .then(|| (host.texture.as_raw() as usize, bytes))
}

/// A whole host copy of title texture `this`, made as its first would be
/// ([`hosted`], not small), beside the one it has: for [`swap_whole`] once
/// its upload has run. `None` at the cap on host texture memory, or if the
/// host refuses it.
pub(crate) fn whole_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !fills(&r.desc) {
        return None;
    }
    let clear = r
        .host
        .clear
        .as_ref()
        .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
    // From the first level its views show now (`crate::levels`); it may
    // grow again only if that cut it, not the mip drop.
    let floor = if may_drop(r) { mip_drop(&r.desc) } else { 0 };
    let (levels, _, _) = levels_drop(r, this, floor);
    let drop = if may_drop(r) { grown_level(floor, levels) } else { 0 };
    let texture = host_texture(&r.desc, drop, r.host.state, clear).ok()?;
    let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
    let origin = match r.backing {
        Backing::Committed(_) => crate::vram::Origin::Committed,
        Backing::Placed { .. } => crate::vram::Origin::Placed,
        Backing::Address(_) => crate::vram::Origin::Address,
    };
    let span = matches!(r.backing, Backing::Address(_)).then(|| {
        let at = r.data() as u64;
        (at, at + footprint(&r.desc).map_or(0, |info| info.size))
    });
    let mut host = HostTexture::new(texture, state, origin, span);
    host.filled = true;
    host.dropped = drop;
    host.held = may_drop(r) && cut_alone(levels, floor, false);
    KINDS[0].fetch_add(1, Relaxed);
    KINDS[1].fetch_add(host.bytes, Relaxed);
    KINDS[6].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(host))
}

/// Puts `whole` ([`whole_copy`], its upload run) in place of the host copy
/// of title texture `this`, if that is still the host texture `small`
/// with no twin and the host wrote nothing into it. The copy made small is
/// retired (a list that holds it, or a submission running now, keeps it),
/// and the staging state of the texture goes with it, as when a copy is
/// let go. The caller makes the heap's slots that showed it again: they
/// then show `whole`. False: nothing changed.
pub(crate) fn swap_whole(this: This, small: usize, whole: std::sync::Arc<HostTexture>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    let all = textures();
    // Not released meanwhile (as in `let_go_for_room`).
    if !all.contains(&(this as usize)) {
        return false;
    }
    // SAFETY: in the table, under its lock.
    let r = unsafe { &*(this as *const Resource) };
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let same = made
        .as_ref()
        .is_some_and(|(host, twin)| twin.is_none() && host.texture.as_raw() as usize == small);
    if !same || crate::texture::host_wrote(this as usize) {
        return false;
    }
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    note_held(r, this, Some(&whole));
    let Some((old, _)) = made.replace((whole, None)) else {
        return false;
    };
    drop(made);
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(old.bytes, Relaxed);
    crate::host::retire(old);
    true
}

/// The bytes of title texture `this` in title memory (its console
/// layout), if it is a texture: about what its host copy takes.
pub(crate) fn texture_bytes(this: This) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    footprint(&r.desc).map(|f| f.size)
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// A title texture whose host copy holds what title memory cannot give a
/// replay, for a replay capture's snapshot (`crate::replay`): the title
/// object, its host copy and twin, whether the title fills it (then the
/// host wrote it by a copy or resolve, or its memory is not all mapped),
/// and for a texture of a view placed in title memory (no title object)
/// its address and description words ([`texture_at`]).
#[cfg(feature = "diagnostics")]
pub(crate) struct Written {
    pub(crate) resource: usize,
    pub(crate) copy: std::sync::Arc<HostTexture>,
    pub(crate) twin: Option<std::sync::Arc<Twin>>,
    pub(crate) filled: bool,
    /// A texture the title fills whose memory is not all mapped: its host
    /// copy holds what was uploaded while it was (a refresh that finds
    /// nothing mapped keeps it, `texture::Staging::refresh`), which a
    /// replay, whose memory there reads as zeros, would not.
    pub(crate) unmapped: bool,
    pub(crate) placed: Option<(u64, [u32; 14])>,
    /// Its title memory: address and bytes.
    pub(crate) span: (u64, u64),
}

/// Every title texture whose host copy is made and holds contents title
/// memory does not: render targets, depth and unordered access textures
/// (with their twins), textures the title fills that the host copied into,
/// and textures the title fills whose memory is not all mapped now
/// (streamed textures, also those of views placed in title memory). In
/// address order.
#[cfg(feature = "diagnostics")]
pub(crate) fn gpu_written() -> Vec<Written> {
    snapshot_textures(false)
}

/// Every texture the title fills whose host copy is made, with what
/// [`gpu_written`] gives of it (for a replay capture's end: those whose
/// title memory the frames did not record, `crate::replay`).
#[cfg(feature = "diagnostics")]
pub(crate) fn filled_live() -> Vec<Written> {
    snapshot_textures(true)
}

#[cfg(feature = "diagnostics")]
fn snapshot_textures(all_filled: bool) -> Vec<Written> {
    use std::sync::atomic::Ordering::Relaxed;
    // Before the textures' lock, as `texture_at` takes the two.
    let placed: std::collections::HashMap<usize, (u64, [u32; 14])> = PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&key, &r)| (r, key))
        .collect();
    let mut written = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let filled = fills(&r.desc);
        let is_placed = r.host.placed.load(Relaxed);
        if !filled && is_placed {
            continue;
        }
        if all_filled && !filled {
            continue;
        }
        let host_wrote = filled && crate::texture::host_wrote(at);
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((copy, twin)) = made.as_ref() else { continue };
        let size = footprint(&r.desc).map_or(0, |f| f.size);
        let unmapped = filled
            && !host_wrote
            && !all_filled
            && size > 0
            && !crate::texture::committed(r.data().cast_const(), size as usize);
        if !all_filled && filled && !host_wrote && !unmapped {
            continue;
        }
        let placed = if is_placed {
            match placed.get(&at) {
                Some(&key) => Some(key),
                None => continue,
            }
        } else {
            None
        };
        written.push(Written {
            resource: at,
            copy: copy.clone(),
            twin: twin.clone(),
            filled,
            unmapped,
            placed,
            span: (r.data() as u64, size),
        });
    }
    written
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

impl HostTexture {
    /// `origin` and `span` (the title memory of a texture the title placed
    /// at an address) for the ledger (`crate::vram`).
    fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        origin: crate::vram::Origin,
        span: Option<(u64, u64)>,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        // SAFETY: a live resource.
        let usage = crate::vram::Use::of(unsafe { texture.GetDesc() }.Flags.0 as u32);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            counted: crate::vram::Counted::new(bytes, origin, usage, span),
            dropped: 0,
            small: false,
            partial: false,
            held: false,
            #[cfg(feature = "diagnostics")]
            uploaded: std::sync::atomic::AtomicBool::new(false),
            first_fill: std::sync::atomic::AtomicU64::new(0),
            first_upload: std::sync::atomic::AtomicU64::new(0),
            print: std::sync::atomic::AtomicU64::new(0),
            source: std::sync::atomic::AtomicU64::new(0),
            holds: std::sync::Mutex::default(),
            pending: crate::same::Pending::default(),
        }
    }

    /// What it holds (`crate::same`).
    pub(crate) fn holds(&self) -> crate::same::Held {
        *self.holds.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// It holds `held` from now on; what it held.
    pub(crate) fn hold(&self, held: crate::same::Held) -> crate::same::Held {
        std::mem::replace(&mut *self.holds.lock().unwrap_or_else(|e| e.into_inner()), held)
    }

    /// The staging buffer its last upload reads was detiled again
    /// (`crate::same::Held::redetiled`).
    pub(crate) fn redetiled(&self) {
        let mut held = self.holds.lock().unwrap_or_else(|e| e.into_inner());
        *held = held.redetiled();
    }

    /// `VICTORY_TEXTURE_SWAP`: an upload into it went to the submission
    /// running now: `span` (address and bytes), every subresource made
    /// from the title memory there; `None`, not all of them were.
    pub(crate) fn note_source(&self, span: Option<(usize, usize)>) {
        let print = span.map_or(0, |(at, len)| crate::standin::head_print(at as u64, len as u64));
        self.source.store(print, std::sync::atomic::Ordering::Relaxed);
    }

    /// An upload into it went to the submission running now (inside a
    /// list's submission-time steps): its first fill, if none was noted,
    /// and the print of the title memory it was made from (`span`:
    /// address and bytes; `None`, not from title memory).
    pub(crate) fn note_fill(&self, span: Option<(usize, usize)>) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some((at, len)) = span {
            self.print.store(crate::standin::head_print(at as u64, len as u64), Relaxed);
        }
        if self.first_fill.load(Relaxed) == 0 {
            let _ = self.first_fill.compare_exchange(0, crate::host::started(), Relaxed, Relaxed);
        }
        // The number `crate::show_after` reads, only where it reads it.
        if crate::show_after::counting() {
            self.note_upload();
        }
    }

    /// An upload into it went to the submission running now, or to one
    /// that has run (`crate::show_after`): its first, if none was noted.
    /// Nothing else of the copy changes.
    pub(crate) fn note_upload(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.first_upload.load(Relaxed) == 0 {
            let _ = self.first_upload.compare_exchange(0, crate::host::started(), Relaxed, Relaxed);
        }
    }
}

/// The VRAM the host would give a texture of (host) description `d`; 0 if
/// it refuses the description.
fn planned_bytes(d: &ResourceDesc) -> u64 {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: the description has the host layout (checked size, same
    // fields), as for the creation.
    let size = unsafe {
        let host_desc = std::ptr::from_ref(d).cast::<D3D12_RESOURCE_DESC>().read();
        host.device.GetResourceAllocationInfo(0, &[host_desc]).SizeInBytes
    };
    if size == u64::MAX { 0 } else { size }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// As [`host_copy`], only if the host copy is made already (a dump of the
/// textures a draw sampled must not make one).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A copy on the card writes title texture `this` (live: the caller's to
/// see to): its host copy, if it has one, holds no upload's bytes from now
/// on (`crate::same`). No use of the copy: nothing is made or noted used.
/// Nothing at all unless what copies hold is noted
/// (`crate::same::noting`).
pub(crate) fn nothing_held(this: This) {
    if !crate::same::noting() || this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    if let Some((copy, _)) = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        copy.hold(crate::same::Held::Nothing);
    }
}

/// Title texture `this`'s host copy if it is `texture` (`crate::same`). No
/// use of the copy: nothing is made or noted used.
pub(crate) fn made_copy_of(
    this: This,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<HostTexture>> {
    use windows::core::Interface;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    made.as_ref().map(|made| made.0.clone()).filter(|copy| copy.texture.as_raw() == texture.as_raw())
}

/// `VICTORY_TEXTURE_STANDIN`: title texture `this`'s host copy if it has
/// one now (none is made by this asking).
pub(crate) fn host_copy_now(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// `crate::show_after`'s counting: title texture `this`'s host copy if it
/// has one now, and nothing else: none is made, and the asking is no use
/// of the texture (the moment of its last use stays what it was, which
/// [`host_copy_now`] sets: a count must leave the copy to be let go as
/// idle exactly when it would have been).
pub(crate) fn host_copy_seen(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(host, _)| host.clone())
}

/// `VICTORY_TEXTURE_STANDIN`: whether a slot the title writes with a view
/// of title texture `this` (placed at `address`, `len` bytes) may show its
/// host copy at once: one a GPU copy filled (`crate::filled`: committed at
/// a submission) or the host writes itself, or one whose first fill went
/// to a submission and whose last upload was of the memory there now (by
/// its print: a texture placed at the same address since with the same
/// description is the same title texture, its copy another image), the
/// memory not being written by a DirectStorage request.
pub(crate) fn copy_shows(this: This, address: u64, len: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    host_copy_now(this).is_some_and(|copy| {
        if crate::texture::host_wrote(this as usize) || !crate::texture::title_written(&copy.texture) {
            return true;
        }
        let print = copy.print.load(Relaxed);
        copy.first_fill.load(Relaxed) != 0
            && print != 0
            && !(crate::watch::title_writes_tracked() && crate::watch::being_written(address as usize, len as usize))
            && crate::standin::head_print(address, len) == print
    })
}

/// `VICTORY_TEXTURE_SWAP` (`crate::swap`): whether title texture `old`
/// (its memory at `old_address`, described by `old_desc`) has a host copy
/// that is a picture of the texture described by `desc` at `address` as
/// its memory is now: both of one image description ([`same_image`]), and
/// the print of the title memory the old copy's last whole upload was
/// made from (`HostTexture::source`) that of both memories now
/// ([`same_picture`]): a texture the title moved or copied elsewhere.
/// Another image of the same size has another print; old memory written
/// since its upload, or let go, too. Never for a copy the host or a copy
/// on the card wrote, nor while the new memory is being written by a
/// DirectStorage request.
pub(crate) fn pictures(old: This, old_address: u64, old_desc: &ResourceDesc, address: u64, desc: &ResourceDesc) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !same_image(old_desc, desc) {
        return false;
    }
    let Some(len) = footprint(desc).map(|f| f.size) else {
        return false;
    };
    let Some(copy) = host_copy_now(old) else {
        return false;
    };
    if crate::texture::host_wrote(old as usize)
        || !crate::texture::title_written(&copy.texture)
        || crate::filled::contains(old as usize)
        || (crate::watch::title_writes_tracked() && crate::watch::being_written(address as usize, len as usize))
    {
        return false;
    }
    let source = copy.source.load(Relaxed);
    source != 0
        && same_picture(source, crate::standin::head_print(old_address, len), crate::standin::head_print(address, len))
}

/// Whether two descriptions are of one image: dimension, size, layers,
/// levels (the full chain resolved), format and samples. Pure, for testing.
pub(crate) fn same_image(a: &ResourceDesc, b: &ResourceDesc) -> bool {
    a.dimension == b.dimension
        && a.dimension != BUFFER
        && (a.width, a.height, a.depth_or_array_size) == (b.width, b.height, b.depth_or_array_size)
        && mip_count(a) == mip_count(b)
        && (a.format, a.sample_count) == (b.format, b.sample_count)
}

/// [`pictures`]' prints (pure, for testing): a copy made from memory of
/// print `source` (0: not known) shows what both memories hold now if
/// each has that print.
pub(crate) fn same_picture(source: u64, old_now: u64, new_now: u64) -> bool {
    source != 0 && old_now == source && new_now == source
}

/// The resource description a placed texture's view names (as words).
pub(crate) fn desc_of_words(desc: &[u32; 14]) -> ResourceDesc {
    // SAFETY: 56 bytes in the description's layout.
    unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }
}

/// `VICTORY_TEXTURE_STANDIN`: what a stand-in needs of the texture placed
/// with the description words `desc`, and plane 0's console layout.
pub(crate) fn standin_desc(desc: &[u32; 14]) -> Option<(crate::standin::TitleDesc, victory_formats::texture::Layout)> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let layout = texture_layout(&d)?.planes.first()?.layout.clone();
    Some((
        crate::standin::TitleDesc {
            dimension: d.dimension,
            width: d.width,
            height: d.height,
            layers: d.depth_or_array_size,
            mips: mip_count(&d),
            format: d.format,
            flags: d.flags,
            samples: d.sample_count.max(1),
        },
        layout,
    ))
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. `Err(true)`: not now, the cap on
/// host texture memory is reached (`crate::vram`); `Err(false)`: the host
/// cannot make it.
fn host_texture(
    desc: &ResourceDesc,
    drop: u32,
    state: u32,
    clear: *const c_void,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource, bool> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return Err(false);
    }
    let host = crate::host::host().ok_or(false)?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // Without its top mips ([`mip_drop`]).
    if drop > 0 {
        d.width >>= drop;
        d.height >>= drop;
        d.mip_levels -= drop as u16;
    }
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    // Past the cap on host texture memory there is no copy (a full VRAM
    // takes more than this process down).
    if !crate::vram::admit(planned_bytes(&d), crate::vram::Use::of(d.flags), &d) {
        return Err(true);
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout (checked size, same
    // fields); the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(
                crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
            ),
            // The same layout: format, then color or depth and stencil.
            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no host texture");
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture.ok_or(false)
}

/// A texture's console memory and description; `None` for buffers.
/// Title texture `this`'s memory, address and bytes (its console layout);
/// `None` for a buffer.
pub(crate) fn texture_span(this: This) -> Option<(usize, usize)> {
    let (at, desc) = texture_memory(this)?;
    Some((at as usize, footprint(&desc)?.size as usize))
}

pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A resource's memory for a capture (`crate::replay`): address, bytes,
/// and whether the resource allocated it itself (committed).
#[cfg(feature = "diagnostics")]
pub(crate) fn replay_span(this: This) -> Option<(u64, u64, bool)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    let len = footprint(&r.desc).map_or(r.desc.width, |info| info.size);
    let owned = matches!(r.backing, Backing::Committed(_));
    Some((r.data() as u64, len, owned))
}

/// A heap's memory for a capture: address and bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_span(this: This) -> Option<(u64, u64)> {
    // SAFETY: the capture passes one of our heaps.
    let heap = unsafe { this.cast::<Heap>().as_ref() }?;
    Some((heap.memory.address(), heap.memory.layout.size() as u64))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            starved: std::sync::atomic::AtomicBool::new(false),
            shrink: std::sync::atomic::AtomicBool::new(false),
            copied: std::sync::atomic::AtomicBool::new(false),
            asked_level: std::sync::atomic::AtomicU32::new(u32::MAX),
            held_at: std::sync::atomic::AtomicU32::new(0),
            grow_queued: std::sync::atomic::AtomicBool::new(false),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            #[cfg(feature = "diagnostics")]
            if crate::replay::replaying()
                && let Some(drops) = REPLAY_DROPS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
            {
                drops.remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            }
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "win64" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "win64" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "win64" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "win64" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A resource description's words without the padding of its layout:
/// words 1 (after the 32-bit dimension, before the 64-bit alignment) and
/// 13 (after the flags). The title leaves there what its stack held, and
/// two views of one texture that differed only in them each got a resource
/// and a host copy of their own, on a card that fills at world entry. They
/// are not part of what a texture is.
pub(crate) fn unpadded(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    (key[1], key[13]) = (0, 0);
    key
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// `VICTORY_TEXTURE_LEVELS` (`crate::levels`): the bytes from the start
/// of a texture placed at `address` with the description words `desc`
/// that its host copy is read from for a view from level `first` on: what
/// the copy's first level and the smaller ones take, that level being the
/// lowest of `first` and what the texture's views asked ([`view_from_level`],
/// [`levels_base`]). [`placed_bytes`] with the rule off and for a texture
/// whose copy keeps every level. Worked out once per description and level
/// on each thread.
pub(crate) fn placed_held_bytes(address: u64, desc: &[u32; 14], first: u32) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::levels::on() || first == 0 {
        return placed_bytes(desc);
    }
    let first = match placed_known(address, desc) {
        Some(t) => {
            let r = resource(t);
            if !may_drop(r) {
                return placed_bytes(desc);
            }
            first.min(r.host.asked_level.load(Relaxed))
        }
        None => first,
    };
    if first == 0 {
        return placed_bytes(desc);
    }
    thread_local! {
        static HELD: std::cell::RefCell<std::collections::HashMap<([u32; 14], u32), Option<u64>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key = (unpadded(desc), first);
    if let Some(known) = HELD.with(|h| h.borrow().get(&key).copied()) {
        return known;
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let bytes = if d.dimension == BUFFER {
        None
    } else {
        let base = levels_base(&d, first);
        let held = texture_layout(&d).and_then(|t| {
            let layout = &t.planes.first()?.layout;
            (base > 0 && !layout.desc.swizzle.xor()).then(|| layout.held_bytes(base))
        });
        held.or_else(|| placed_bytes(desc))
    };
    HELD.with(|h| {
        let mut h = h.borrow_mut();
        // A few thousand descriptions; bounded all the same.
        if h.len() >= 1 << 16 {
            h.clear();
        }
        h.insert(key, bytes);
    });
    bytes
}

/// The format of a 2D texture placed with the description words `desc`
/// (`None` for any other dimension).
pub(crate) fn placed_kind(desc: &[u32; 14]) -> Option<u32> {
    const TEXTURE_2D: u32 = 3;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    (d.dimension == TEXTURE_2D).then_some(d.format)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, unpadded(desc)))?;
    Some(*found as This)
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the padding words ([`unpadded`]). Views the title writes now
    // come without them (`crate::descriptor::placed_clean`); a replay of a
    // capture made before may still carry them.
    let key = unpadded(desc);
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "win64" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "win64" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "win64" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "win64" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "win64" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "win64" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "win64" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "win64" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod partial_tests {
    use super::mip_ends;

    /// Mip 0 runs to the slice's end, each smaller one to the start of the
    /// one before; the tail and any offset out of order end the list.
    #[test]
    fn each_mip_ends_where_the_larger_one_starts() {
        let offsets = [0x4_0000u64, 0x1_0000, 0x4000, 0];
        assert_eq!(
            mip_ends(offsets.into_iter(), 3, 0x14_0000),
            [(0x4_0000, 0x14_0000), (0x1_0000, 0x4_0000), (0x4000, 0x1_0000)]
        );
        assert_eq!(mip_ends(offsets.into_iter(), 1, 0x14_0000), [(0x4_0000, 0x14_0000)]);
        assert_eq!(mip_ends([0u64, 0x100].into_iter(), 2, 0x1000), [(0, 0x1000)]);
        assert!(mip_ends([0x2000u64].into_iter(), 1, 0x1000).is_empty());
    }
}

#[cfg(test)]
mod swap_picture_tests {
    use super::*;

    fn image(width: u64, height: u32, mips: u16, format: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    #[test]
    fn an_old_copy_stands_for_a_new_view_only_if_it_is_the_same_picture() {
        let poster = image(512, 512, 10, 71);
        assert!(same_image(&poster, &poster));
        // Another size, levels or format: another image, whatever it holds.
        assert!(!same_image(&poster, &image(512, 256, 10, 71)));
        assert!(!same_image(&poster, &image(512, 512, 9, 71)));
        assert!(!same_image(&poster, &image(512, 512, 10, 77)));
        // The full chain resolved: 0 levels is 10 at 512.
        assert!(same_image(&poster, &image(512, 512, 0, 71)));
        // A buffer is no image.
        let buffer = ResourceDesc { dimension: BUFFER, ..poster };
        assert!(!same_image(&buffer, &buffer));
        // The prints: the copy's source, the old memory and the new one
        // alike (a texture moved), else not; an unknown source never.
        assert!(same_picture(7, 7, 7));
        assert!(!same_picture(7, 7, 8), "another poster of the same size");
        assert!(!same_picture(7, 8, 8), "the old memory written since its upload");
        assert!(!same_picture(0, 0, 0), "no print noted");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// [`room_balance`] as it was before the memory guards (169e7985),
    /// written out: what [`balance_of`] must give with no guard on.
    fn balance_before(limit: Option<u64>, filled: u64, memory: Option<(u64, u64)>, percent: u64) -> Balance {
        const FLOOR: u64 = 2 << 30;
        const WITHOUT_BUDGET: u64 = 4 << 30;
        let balance = |line: u64, used: Option<u64>| {
            let at = used.unwrap_or(filled);
            Balance { left: line.saturating_sub(at), over: at.saturating_sub(line), used, filled }
        };
        if let Some(limit) = limit {
            return balance(limit, None);
        }
        let video = match memory {
            Some((budget, used)) => balance(budget / 100 * percent, Some(used)),
            None => balance(WITHOUT_BUDGET, None),
        };
        if filled < FLOOR {
            return Balance { left: video.left.max(FLOOR - filled), over: 0, ..video };
        }
        video
    }

    const MB: u64 = 1 << 20;

    /// The cases the queue's balance is asked in: a limit set or not, the
    /// card's use known or not, the copies under and over the 2 GiB floor,
    /// the card under, at and over its line.
    fn balance_cases() -> Vec<(Option<u64>, u64, Option<(u64, u64)>)> {
        let mut cases = Vec::new();
        for limit in [None, Some(3000 * MB)] {
            for filled in [0, 700, 2047, 2048, 3500, 5000].map(|mb| mb * MB) {
                cases.push((limit, filled, None));
                for budget in [1024, 6000, 10_200].map(|mb| mb * MB) {
                    for used in [0, 900, 5000, 5400, 5401, 6000, 9500, 12_000].map(|mb| mb * MB) {
                        cases.push((limit, filled, Some((budget, used))));
                    }
                }
            }
        }
        cases
    }

    /// With no memory guard on (`crate::guards::queue_line` and
    /// `floor_within` give back what they are given), the queue's balance
    /// is what it was before them. And the real ones do give it back when
    /// their switches are unset, as they are in a test run.
    #[test]
    fn the_queues_balance_is_as_it_was_with_no_guard_on() {
        let unset = ["VICTORY_TARGET_RESERVE_MB", "VICTORY_ROOM_MARGIN_MB"].iter().all(|name| std::env::var_os(name).is_none());
        for (limit, filled, memory) in balance_cases() {
            for percent in [50, 90, 97] {
                let before = balance_before(limit, filled, memory, percent);
                let off = balance_of(limit, filled, || memory, || percent, |_, line, used| (line, used), |floor, _, _| floor);
                assert_eq!(off, before, "{limit:?} {filled} {memory:?} {percent}");
                if unset {
                    let real =
                        balance_of(limit, filled, || memory, || percent, crate::guards::queue_line, crate::guards::floor_within);
                    assert_eq!(real, before, "{limit:?} {filled} {memory:?} {percent}");
                }
            }
        }
        // A limit set: the card is not asked at all.
        let asked = std::cell::Cell::new(false);
        let memory = || {
            asked.set(true);
            Some((6000 * MB, 0))
        };
        balance_of(Some(MB), 0, memory, || panic!("no line by the card"), |_, _, _| panic!("no guard"), |_, _, _| panic!());
        assert!(!asked.get());
    }

    /// [`balance_of`] with a `margin` and a `reserve` asked for (bytes; 0:
    /// off), all of the reserve in effect kept: the guards' arithmetic
    /// (`crate::guards::guarded`, `floor_guarded`) where `room_balance`
    /// has their switches.
    fn balance_guarded(limit: Option<u64>, filled: u64, memory: Option<(u64, u64)>, margin: u64, reserve: u64) -> Balance {
        balance_of(
            limit,
            filled,
            || memory,
            || 90,
            |budget, line, used| {
                let (line, at, _) = crate::guards::guarded(reserve, margin, budget, line, used, |kept| kept);
                (line, at)
            },
            |floor, budget, used| crate::guards::floor_guarded(margin, floor, budget, used),
        )
    }

    /// With guards on (a margin under the budget, room kept for targets)
    /// the queue never has more room than without, the card's use told on
    /// is the driver's, and a limit set by hand is not theirs to change.
    #[test]
    fn the_queues_balance_only_loses_room_to_the_guards() {
        for (limit, filled, memory) in balance_cases() {
            let off = balance_before(limit, filled, memory, 90);
            for margin in [0, 256, 1000, 9000].map(|mb| mb * MB) {
                for reserve in [0, 300, 1316].map(|mb| mb * MB) {
                    let on = balance_guarded(limit, filled, memory, margin, reserve);
                    let case = format!("{limit:?} {filled} {memory:?} margin {margin} reserve {reserve}: {on:?} {off:?}");
                    assert!(on.left <= off.left, "{case}");
                    assert_eq!((on.used, on.filled), (off.used, off.filled), "{case}");
                    // Over the line by no less, but under the floor nothing
                    // is ever over (the floor's room is what the margin cuts).
                    assert!(on.over >= off.over, "{case}");
                    if limit.is_some() || memory.is_none() || (margin == 0 && reserve == 0) {
                        assert_eq!(on, off, "{case}");
                    }
                }
            }
        }
        // 6,000 MiB of budget, 3,000 in use, 3,000 of copies: 2,400 MiB of
        // room at nine tenths; 1,316 MiB kept for targets leave 1,084, and
        // a margin of 1,000 MiB (the line at 5,000) 684.
        let on = |used: u64, margin: u64, reserve: u64| {
            balance_guarded(None, 3000 * MB, Some((6000 * MB, used * MB)), margin * MB, reserve * MB)
        };
        assert_eq!(on(3000, 0, 0).left, 2400 * MB);
        assert_eq!(on(3000, 0, 1316).left, 1084 * MB);
        assert_eq!(on(3000, 1000, 1316).left, 684 * MB);
        assert_eq!((on(4000, 1000, 1316).left, on(4000, 1000, 1316).over), (0, 316 * MB));
        // Under the floor (500 MiB of copies): 1,548 MiB whatever the card
        // holds; with a margin of 256 MiB only what is left under it.
        let under = |used: u64, margin: u64| balance_guarded(None, 500 * MB, Some((6000 * MB, used * MB)), margin * MB, 0);
        assert_eq!((under(5900, 0).left, under(5900, 0).over), (1548 * MB, 0));
        assert_eq!((under(5000, 256).left, under(5000, 256).over), (744 * MB, 0));
        assert_eq!((under(5900, 256).left, under(5900, 256).over), (0, 0));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "win64" fn(This) -> u32;
    type Map = extern "win64" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "win64" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    /// `VICTORY_TEXTURE_LEVELS`: a copy starts at the view's first level
    /// only for a 2D texture of one slice and one sample the title fills,
    /// with whole blocks there; any other keeps every level.
    #[test]
    fn copies_from_the_first_viewed_level_are_2d_textures_the_title_fills() {
        let bc1 = texture(512, 512, 71, 10);
        assert_eq!(levels_base(&bc1, 0), 0);
        assert_eq!(levels_base(&bc1, 2), 2);
        assert_eq!(levels_base(&bc1, 9), 7, "whole blocks of four");
        assert_eq!(levels_base(&texture(512, 512, 28, 10), 9), 9, "one texel a block");
        assert_eq!(levels_base(&texture(1000, 600, 28, 10), 5), 3, "exact halving");
        assert_eq!(levels_base(&texture(512, 512, 71, 1), 3), 0, "one level");
        assert_eq!(levels_base(&ResourceDesc { depth_or_array_size: 6, ..bc1 }, 2), 0, "an array");
        assert_eq!(levels_base(&ResourceDesc { sample_count: 4, ..bc1 }, 2), 0, "multisampled");
        assert_eq!(levels_base(&ResourceDesc { flags: 1, ..bc1 }, 2), 0, "a target");
        assert_eq!(levels_base(&ResourceDesc { flags: 4, ..bc1 }, 2), 0, "unordered access");
        assert_eq!(levels_base(&ResourceDesc { dimension: 4, ..bc1 }, 2), 0, "a volume");
        assert_eq!(levels_base(&ResourceDesc { format: 0, ..bc1 }, 2), 0, "no known format");
    }

    /// `VICTORY_TEXTURE_LEVELS`: only a copy the rule alone cut may grow,
    /// and a grown copy starts no lower than the mip drop. A copy made
    /// small at level 4 for room whose views ask level 2 is not the rule's
    /// to grow (its room line decides), and a copy at level 1 that the mip
    /// drop alone also cuts to 1 is not grown to the same level again.
    #[test]
    fn only_copies_the_rule_alone_cut_grow_and_never_to_the_same_level() {
        assert!(cut_alone(3, 0, false));
        assert!(cut_alone(3, 1, false), "the rule cut more than the mip drop");
        assert!(!cut_alone(1, 1, false), "the mip drop cut it as much");
        assert!(!cut_alone(2, 4, false), "made small at 4");
        assert!(!cut_alone(5, 4, true), "cut for room too");
        assert!(!cut_alone(0, 0, false));
        // A copy the rule cut at 3, the mip drop at 1, a view from 0: to 1.
        assert_eq!(grown_level(1, 0), 1);
        assert!(crate::levels::grows(3, grown_level(1, 0)));
        // A copy at 1 under the mip drop's 1: no growth to 1 again.
        assert!(!crate::levels::grows(1, grown_level(1, 0)));
        assert_eq!(grown_level(0, 2), 2);
    }

    /// `VICTORY_TEXTURE_LEVELS`: a view of a level the copy lacks queues
    /// its growth once, every such view until the pass takes it queues it
    /// again (an ask is never lost), a copy made after a view asked lower
    /// queues itself, and a let go forgets both. No device: the texture is
    /// made on first use.
    #[test]
    fn a_growth_ask_is_queued_once_and_never_lost() {
        let _queue = crate::levels::TEST_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let memory: &'static mut [u8] = Box::leak(vec![0u8; 4096].into_boxed_slice());
        let address = memory.as_mut_ptr() as u64;
        let desc = texture(512, 512, 71, 10);
        let mut words = [0u32; 14];
        words[0] = desc.dimension;
        words[4] = desc.width as u32;
        words[6] = desc.height;
        words[7] = u32::from(desc.depth_or_array_size) | u32::from(desc.mip_levels) << 16;
        words[8] = desc.format;
        words[9] = desc.sample_count;
        let t = texture_at(address, &words).expect("a placed texture");
        let r = resource(t);
        let queued = |t: This| {
            let all = crate::levels::take_grow(usize::MAX);
            let n = all.iter().filter(|&&x| x == t as usize).count();
            crate::levels::grow_again(&all.into_iter().filter(|&x| x != t as usize).collect::<Vec<_>>());
            n
        };
        // No copy yet: the ask is noted only.
        asked_from(r, t, 3);
        assert_eq!(r.host.asked_level.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(queued(t), 0);
        // A copy from level 3: views from 3 or higher ask nothing.
        mark_held(r, t, Some(3));
        asked_from(r, t, 3);
        asked_from(r, t, 5);
        assert!(!r.host.grow_queued.load(std::sync::atomic::Ordering::SeqCst));
        // From 1 and 0: queued once.
        asked_from(r, t, 1);
        asked_from(r, t, 0);
        assert_eq!(queued(t), 1);
        // Taken by the pass (`queued` took it out): the next view asks again.
        growth_taken(t);
        asked_from(r, t, 1);
        assert_eq!(queued(t), 1);
        growth_taken(t);
        // Put back after a failed start, unless a view queued it meanwhile.
        assert!(growth_back(t));
        assert!(!growth_back(t));
        growth_taken(t);
        // A copy made from level 4 while a view asked from 0 meanwhile
        // queues itself.
        mark_held(r, t, Some(4));
        assert_eq!(queued(t), 1);
        growth_taken(t);
        // Let go: no copy, nothing asked; a view of level 0 asks nothing.
        mark_held(r, t, None);
        assert_eq!(r.host.asked_level.load(std::sync::atomic::Ordering::SeqCst), u32::MAX);
        asked_from(r, t, 0);
        assert_eq!(queued(t), 0);
        // A copy no rule cut (0) never grows.
        mark_held(r, t, Some(0));
        asked_from(r, t, 0);
        assert_eq!(queued(t), 0);
        assert_eq!(held_level(t), 0);
    }

    /// A texture made small for want of room (512 a side unless
    /// `VICTORY_TEXTURE_SMALL_PX` is set) loses mips until its longer side
    /// fits, one at least, keeping a mip and whole blocks of four.
    #[test]
    fn textures_made_small_keep_a_mip_and_whole_blocks() {
        if std::env::var_os("VICTORY_TEXTURE_SMALL_PX").is_some() {
            return;
        }
        assert_eq!(small_drop(&texture(4096, 4096, 98, 13)), 3);
        assert_eq!(small_drop(&texture(2048, 1024, 71, 12)), 2);
        assert_eq!(small_drop(&texture(1024, 1024, 71, 11)), 1);
        assert_eq!(small_drop(&texture(256, 256, 71, 9)), 1, "one at least");
        assert_eq!(small_drop(&texture(2048, 2048, 71, 1)), 0, "one mip only");
        assert_eq!(small_drop(&texture(2048, 8, 71, 12)), 1, "blocks of four whole");
        assert_eq!(small_drop(&texture(2048, 4, 71, 12)), 0, "blocks of four whole");
        assert_eq!(small_drop(&texture(128, 128, 71, 8)), 0, "under 256");
        assert_eq!(small_drop(&texture(1920, 1024, 71, 11)), 0, "not a power of two");
        assert_eq!(small_drop(&texture(2048, 2048, 28, 12)), 0, "not block-compressed");
        assert_eq!(small_drop(&ResourceDesc { flags: 1, ..texture(2048, 2048, 71, 12) }), 0, "a target");
        let big = small_bytes(&texture(2048, 2048, 98, 12)).unwrap();
        let whole = footprint(&texture(2048, 2048, 98, 12)).unwrap().size;
        assert!(big * 8 < whole, "{big} of {whole}");
    }

    /// Only big block-compressed power-of-two 2D textures the title fills
    /// may lose a mip; subresources map past the dropped mips.
    #[test]
    fn only_big_compressed_sampled_textures_lose_a_mip() {
        let bc1 = texture(2048, 1024, 71, 12);
        assert!(mip_droppable(&bc1));
        assert!(!mip_droppable(&texture(512, 2048, 71, 12)), "under 1024");
        assert!(!mip_droppable(&texture(1920, 1088, 71, 11)), "not a power of two");
        assert!(!mip_droppable(&texture(2048, 2048, 28, 12)), "not block-compressed");
        assert!(!mip_droppable(&texture(2048, 2048, 98, 2)), "two mips");
        assert!(!mip_droppable(&ResourceDesc { flags: 1, ..bc1 }), "a target");
        assert!(!mip_droppable(&ResourceDesc { flags: 4, ..bc1 }), "unordered access");
        assert!(!mip_droppable(&ResourceDesc { dimension: TEXTURE_3D, ..bc1 }), "3D");
        assert!(!mip_droppable(&ResourceDesc { sample_count: 4, ..bc1 }), "multisampled");
        assert_eq!(dropped_mips(&bc1, 1024), 1);
        assert_eq!(dropped_mips(&bc1, 2048), 0);
        assert_eq!(dropped_mips(&bc1, 0), 0);
        // 12 title mips, 1 dropped: 11 per slice on the host.
        assert_eq!(host_subresource(0, 12, 1), None);
        assert_eq!(host_subresource(1, 12, 1), Some(0));
        assert_eq!(host_subresource(11, 12, 1), Some(10));
        assert_eq!(host_subresource(12, 12, 1), None);
        assert_eq!(host_subresource(13, 12, 1), Some(11));
        assert_eq!(host_subresource(7, 12, 0), Some(7));
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "win64" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "win64" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "win64" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "win64" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "win64" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "win64" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn copyable_footprints_handles_large_mips_and_overflows_without_panicking() {
        let null = std::ptr::null();
        // 3D texture with mip >= 32 and 2D texture with mip >= 64: shifts clamp to 1.
        let tex3d = ResourceDesc {
            dimension: TEXTURE_3D,
            depth_or_array_size: 16,
            ..texture(16, 16, 28, 40)
        };
        let (mut layout, mut rows, mut size, mut total) = (NO_FOOTPRINT, 0, 0, 0);
        copyable_footprints(null, &tex3d, 32, 1, 0, &mut layout, &mut rows, &mut size, &mut total);
        assert_eq!((layout.width, layout.height, layout.depth, rows, size), (1, 1, 1, 1, 4));
        assert_eq!(total, 4);

        let tex2d = texture(16, 16, 28, 70);
        copyable_footprints(null, &tex2d, 64, 1, 0, &mut layout, &mut rows, &mut size, &mut total);
        assert_eq!((layout.width, layout.height, layout.depth, rows, size), (1, 1, 1, 1, 4));
        assert_eq!(total, 4);

        // Overflowing subresource index, base offset, and buffer width yield the
        // documented all-ones sentinel without panicking.
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows2, mut sizes2) = ([0; 2], [0; 2]);
        copyable_footprints(
            null,
            &tex2d,
            u32::MAX,
            2,
            0,
            layouts.as_mut_ptr(),
            rows2.as_mut_ptr(),
            sizes2.as_mut_ptr(),
            &mut total,
        );
        assert_eq!((layouts[1], rows2[1], sizes2[1], total), (NO_FOOTPRINT, u32::MAX, u64::MAX, u64::MAX));

        copyable_footprints(
            null,
            &texture(16, 16, 28, 1),
            0,
            1,
            u64::MAX - 16,
            &mut layout,
            &mut rows,
            &mut size,
            &mut total,
        );
        assert_eq!((layout, rows, size, total), (NO_FOOTPRINT, u32::MAX, u64::MAX, u64::MAX));

        copyable_footprints(
            null,
            &buffer(u64::MAX - 1),
            0,
            1,
            0,
            &mut layout,
            &mut rows,
            &mut size,
            &mut total,
        );
        assert_eq!((layout, rows, size, total), (NO_FOOTPRINT, u32::MAX, u64::MAX, u64::MAX));
    }

    /// The texture `alias_of` finds comes with a reference of its own: it
    /// outlives the title's last release until the guard goes, and one
    /// whose count is already 0 (its last release under way) is not found.
    /// No device: textures are made on first use. That the reference is
    /// taken under the table's lock is not seen from one thread.
    #[test]
    fn the_alias_source_is_kept_and_refused_at_zero() {
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const RENDER_TARGET: u32 = 0x1;
        // Title memory of its own, so no other test's textures are there.
        let memory: &'static mut [u8] = Box::leak(vec![0u8; 4096].into_boxed_slice());
        let address = memory.as_mut_ptr() as u64;
        // A view in R32_FLOAT placed where an R32_UINT target lives.
        let target_desc = ResourceDesc {
            flags: RENDER_TARGET,
            ..texture(4, 4, 42, 1)
        };
        let target = || {
            let mut out = null;
            assert_eq!(create_at_address(null, address, &target_desc, 0, null.cast(), iid, &mut out), S_OK);
            out
        };
        let view_desc = texture(4, 4, 41, 1);
        let mut words = [0u32; 14];
        words[0] = view_desc.dimension;
        words[4] = view_desc.width as u32;
        words[6] = view_desc.height;
        words[7] = u32::from(view_desc.depth_or_array_size) | u32::from(view_desc.mip_levels) << 16;
        words[8] = view_desc.format;
        words[9] = view_desc.sample_count;
        let view = texture_at(address, &words).expect("a placed view");
        // The count, read as one more reference and back.
        let count = |this: This| {
            let n = object::add_ref(this) - 1;
            object::release(this);
            n
        };

        let first = target();
        let kept = alias_of(view).expect("the target under the view");
        assert_eq!(kept.this(), first);
        assert_eq!(count(first), 2);
        // The title's last release: the texture lives on, and is found.
        assert_eq!(object::release_boxed::<Resource>(first), 1);
        assert!(alias_of(view).is_some_and(|again| again.this() == first));
        assert_eq!(count(first), 1);
        drop(kept);
        assert!(alias_of(view).is_none(), "freed with the guard, out of the table");

        // At 0 (its Drop not yet run): not found, the count left at 0.
        let second = target();
        assert_eq!(object::release(second), 0);
        assert!(alias_of(view).is_none());
        assert_eq!(object::add_ref(second), 1);
        assert_eq!(object::release_boxed::<Resource>(second), 0);
    }
}
