//! How a present's planes reach the window: each plane's source
//! rectangle, scaled into its destination, drawn into the swap chain's
//! back buffer in order (the first as it is, the others blended over it),
//! as the console's display hardware composes them.
//!
//! A present names its planes (`ID3D12CommandQueue::PresentX`, the
//! queue's slot 0x100): an array of 0x48-byte records,
//! `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (`crate::queue::Plane`): frame
//! token (+0x0), resource count (+0x8), resources (+0x10), as the ports
//! that compose two planes read them; and, our reading of the rest, their
//! source rectangles (`RECT`s, +0x18, optional), their destination
//! placements (+0x20, optional), colour space (+0x28) and flags (+0x2c).
//! Each plane's first resource is shown, as in those ports. Grand Theft
//! Auto VI presents one plane as Series X and two as Series S: the game
//! (1920x1080 or what the display mode makes it) and the interface
//! (3840x2160: menus, loading screens, prompts), which was not shown, so
//! everything before gameplay was black.
//!
//! The swap chain stays the size of the first plane's texture (as when it
//! was copied); the pass scales each source rectangle into its placement,
//! or, without one, into the largest rectangle of its shape that the
//! window holds, centred (bars black). A single plane shown whole and
//! unscaled (Series X) is still copied. The scaling is a draw with the
//! emitted pixel shader `victory_shader::emit::ours::present_ps` (Linux
//! has no HLSL compiler; Windows compiles [`PRESENT`]): bilinear, so the
//! 4K interface is averaged down into a 1080p window.
//!
//! Switches (read once):
//! - `VICTORY_COMPOSE` (default on; `0`: off): the planes past the first
//!   are laid over it. Off, the first plane only is shown (scaled).
//! - `VICTORY_PRESENT_RECT` (default on; `0`: off): the planes' source
//!   rectangles and placements are used. Off, the first plane's first
//!   resource is copied 1:1, as before the pass (nothing composed).
//! - `VICTORY_PRESENT_PLACEMENT` (default on; `0`: off): placements are
//!   taken when they read as fractions of the window. Off, each plane
//!   fills the window keeping its shape.
//! - `VICTORY_PRESENT_BLEND` (default `premultiplied`; `straight`:
//!   straight alpha), or `VICTORY_PLANE_PREMULTIPLIED` (the NVIDIA port's
//!   name; `0`: straight, `1`: premultiplied) when the first is unset: how
//!   the planes past the first are blended. Premultiplied (`ONE,
//!   INV_SRC_ALPHA`) as upstream's present and VertexArchitect's port: an
//!   interface drawn with the usual alpha blending onto a target cleared
//!   to zero holds premultiplied colour, so straight alpha multiplies it
//!   by alpha again and darkens text edges and translucent panels (opaque
//!   art and empty texels look the same either way). The NVIDIA port's
//!   default, straight, is the minority choice.
//!
//! - `VICTORY_NAN_EXACT` (default off; `1`: on; `crate::nan_exact`): a
//!   NaN or +infinity texel of a plane is drawn as 1 and -infinity as 0,
//!   told by the bits, instead of a NaN that the back buffer stores as
//!   black.
//!
//! shortcut: colour spaces and plane flags are logged
//! (`crate::queue`), not used.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface as _;

use crate::host::{Host, host, transition};

/// Whether the planes' rectangles are used (`VICTORY_PRESENT_RECT`, on
/// unless `0`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var("VICTORY_PRESENT_RECT").ok().as_deref(), true))
}

/// Whether the planes past the first are laid over it
/// (`VICTORY_COMPOSE`, on unless `0`).
pub(crate) fn compose() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var("VICTORY_COMPOSE").ok().as_deref(), true))
}

/// A plane's placement words as the pass takes them: `None` with
/// `VICTORY_PRESENT_PLACEMENT=0` (each plane then fills the window, its
/// shape kept).
pub(crate) fn placement(place: Option<[u32; 4]>) -> Option<[u32; 4]> {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| switch(std::env::var("VICTORY_PRESENT_PLACEMENT").ok().as_deref(), true));
    place.filter(|_| on)
}

/// Premultiplied alpha for the planes past the first (default;
/// `VICTORY_PRESENT_BLEND=straight`, or with that unset
/// `VICTORY_PLANE_PREMULTIPLIED=0`: straight alpha).
fn premultiplied() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        premultiplied_from(
            std::env::var("VICTORY_PRESENT_BLEND").ok().as_deref(),
            std::env::var("VICTORY_PLANE_PREMULTIPLIED").ok().as_deref(),
        )
    })
}

/// `VICTORY_PRESENT_BLEND` (`premultiplied` or `straight`) decides when it
/// names one; otherwise `VICTORY_PLANE_PREMULTIPLIED` (`0` or `1`);
/// otherwise premultiplied.
fn premultiplied_from(blend: Option<&str>, port: Option<&str>) -> bool {
    match blend.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("premultiplied") => true,
        Some(v) if v.eq_ignore_ascii_case("straight") => false,
        _ => switch(port, true),
    }
}

fn switch(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

/// One resource of a present plane, as [`Host::present`] shows it.
pub(crate) struct Layer<'a> {
    pub(crate) texture: &'a ID3D12Resource,
    /// Its host state, which it is left in.
    pub(crate) state: u32,
    /// The texels shown (left, top, right, bottom); `None`: all of them.
    pub(crate) source: Option<[i32; 4]>,
    /// The placement record's four words; `None`: none given.
    pub(crate) place: Option<[u32; 4]>,
}

/// `count` items at `at` in title memory, `None` if the pointer is null or
/// (Linux) the memory cannot be read.
pub(crate) fn title_array<T: Copy>(at: *const T, count: usize) -> Option<Vec<T>> {
    if at.is_null() || count == 0 {
        return None;
    }
    #[cfg(not(windows))]
    if !crate::host::readable(at.cast(), count * size_of::<T>()) {
        return None;
    }
    // SAFETY: `count` items of title memory (on Linux checked readable).
    Some((0..count).map(|i| unsafe { at.add(i).read_unaligned() }).collect())
}

/// The source rectangle in texels, clamped to a texture of `width` by
/// `height`: the whole texture if none or an empty one is given.
pub(crate) fn texels(source: Option<[i32; 4]>, width: u32, height: u32) -> [u32; 4] {
    let (w, h) = (width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32);
    match source {
        Some([l, t, r, b]) => {
            let [l, r] = [l.clamp(0, w), r.clamp(0, w)];
            let [t, b] = [t.clamp(0, h), b.clamp(0, h)];
            if r > l && b > t {
                [l as u32, t as u32, r as u32, b as u32]
            } else {
                [0, 0, width, height]
            }
        }
        None => [0, 0, width, height],
    }
}

/// The placement as fractions of the window (left, top, right, bottom),
/// if its four words read as such: zero or normal floats from 0 to 1 (a
/// hair of slack), right of left and below top by a hundredth at least.
/// Whole numbers (pixels) read as floats are tiny denormals: not taken,
/// or the picture would shrink to nothing.
// shortcut: the record is read as four floats, as one port of these
// planes does; the log shows the raw words for any other layout.
pub(crate) fn fractions(place: Option<[u32; 4]>) -> Option<[f32; 4]> {
    let [l, t, r, b] = place?.map(f32::from_bits);
    let fits = [l, t, r, b]
        .iter()
        .all(|v| (*v == 0.0 || v.is_normal()) && (-0.01..=1.01).contains(v));
    (fits && r - l >= 0.01 && b - t >= 0.01).then(|| [l, t, r, b].map(|v| v.clamp(0.0, 1.0)))
}

/// Where a `texels` rectangle goes in a `width` by `height` window, in
/// pixels (left, top, right, bottom): the placement if it has one, else
/// the largest rectangle of the source's shape, centred.
pub(crate) fn destination(texels: [u32; 4], place: Option<[u32; 4]>, width: u32, height: u32) -> [f32; 4] {
    let (w, h) = (width as f32, height as f32);
    if let Some([l, t, r, b]) = fractions(place) {
        return [l * w, t * h, r * w, b * h];
    }
    let (sw, sh) = ((texels[2] - texels[0]) as f32, (texels[3] - texels[1]) as f32);
    let scale = (w / sw).min(h / sh);
    let (dw, dh) = (sw * scale, sh * scale);
    // Whole pixels, so an exact fit leaves no seam of bar.
    let (dw, dh) = (dw.round().min(w), dh.round().min(h));
    let (l, t) = (((w - dw) / 2.0).floor(), ((h - dh) / 2.0).floor());
    [l, t, l + dw, t + dh]
}

/// The pixel shader's constants after the view slot, mapping a window
/// pixel's position to the source (texel centres at whole numbers) and
/// clamping it to the rectangle's first and last texel centres:
/// `[sx, sy, ox, oy, lx, ly, hx, hy]`.
pub(crate) fn mapping(texels: [u32; 4], dest: [f32; 4]) -> [f32; 8] {
    let [sl, st, sr, sb] = texels.map(|v| v as f32);
    let [dl, dt, dr, db] = dest;
    let sx = (sr - sl) / (dr - dl).max(f32::MIN_POSITIVE);
    let sy = (sb - st) / (db - dt).max(f32::MIN_POSITIVE);
    [sx, sy, sl - dl * sx - 0.5, st - dt * sy - 0.5, sl, st, sr - 1.0, sb - 1.0]
}

/// The whole of a `width` by `height` texture shown 1:1 over a window of
/// that size: a copy shows it as well.
pub(crate) fn plain(texels: [u32; 4], dest: [f32; 4], width: u32, height: u32) -> bool {
    texels == [0, 0, width, height] && dest == [0.0, 0.0, width as f32, height as f32]
}

/// The format a presented texture is read as: its family's plain one
/// (UNORM rather than sRGB, so the bytes reach the window as a copy takes
/// them). `None`: not one we read.
pub(crate) fn view_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match format.0 {
        2 => 2,
        9..=14 => 10,
        23..=25 => 24,
        26 => 26,
        27..=32 => 28,
        87 | 90 | 91 => 87,
        88 | 92 | 93 => 88,
        _ => return None,
    }))
}

/// The pass in HLSL (Windows; Linux draws with the emitted shaders, which
/// take the view's heap slot from the first constant where this has a
/// descriptor table).
#[cfg(windows)]
const PRESENT: &str = r#"
#define RS "RootConstants(num32BitConstants = 12, b0), DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
cbuffer Map : register(b0) { uint slot; float sx, sy, ox, oy, lx, ly, hx, hy; };
Texture2DArray<float4> picture : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
// CLEAN (`VICTORY_NAN_EXACT`, [`source`]): a NaN or +infinity texel is 1,
// -infinity 0, told by the bits (`victory_shader::emit::ours::present_clean`).
// Without it the program is, token for token, the one it was.
#if CLEAN
float clean(float x) {
    uint b = asuint(x);
    return (b & 0x7FFFFFFFu) >= 0x7F800000u ? (b == 0xFF800000u ? 0.0 : 1.0) : x;
}
float4 texel(int4 at) {
    float4 t = picture.Load(at);
    return float4(clean(t.r), clean(t.g), clean(t.b), clean(t.a));
}
#define TEXEL(at) texel(at)
#else
#define TEXEL(at) picture.Load(at)
#endif
[RootSignature(RS)]
float4 present(float4 p : SV_Position) : SV_Target {
    float2 u = min(max(p.xy * float2(sx, sy) + float2(ox, oy), float2(lx, ly)), float2(hx, hy));
    int2 a = int2(u);
    float2 f = u - float2(a);
    int2 b = min(a + 1, int2(hx, hy));
    float4 top = lerp(TEXEL(int4(a.x, a.y, 0, 0)), TEXEL(int4(b.x, a.y, 0, 0)), f.x);
    float4 bottom = lerp(TEXEL(int4(a.x, b.y, 0, 0)), TEXEL(int4(b.x, b.y, 0, 0)), f.x);
    return lerp(top, bottom, f.y);
}
"#;

/// [`PRESENT`] with its setting in front.
#[cfg(windows)]
fn source(clean: bool) -> String {
    format!("#define CLEAN {}\n{PRESENT}", u8::from(clean))
}

/// Views of presented textures, in a heap of ours used as a ring.
/// shortcut: a view must last until its present has run; with a few
/// planes a present and two presents in the air the ring is far from
/// coming round.
const VIEWS: u32 = 64;

type Pipeline = (ID3D12RootSignature, ID3D12PipelineState);

/// The pass's heap of views and, per target format and blending, its
/// root signature and pipeline, made when first needed (`None`: the host
/// refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    #[cfg(windows)]
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(i32, bool, Option<Pipeline>)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                #[cfg(windows)]
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

impl Pass {
    fn pipeline(&self, format: DXGI_FORMAT, blended: bool) -> Option<Pipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (format.0, blended)) {
            return pipeline.clone();
        }
        let pipeline = match make(format, blended) {
            Ok(pipeline) => {
                tracing::info!(format = format.0, blended, "present pass made: planes are scaled into the window");
                Some(pipeline)
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    format = format.0,
                    blended,
                    "no present pass: the first plane is copied 1:1 (its source rectangle not scaled)"
                );
                None
            }
        };
        made.push((format.0, blended, pipeline.clone()));
        pipeline
    }
}

fn make(format: DXGI_FORMAT, blended: bool) -> windows::core::Result<Pipeline> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    #[cfg(windows)]
    let (vs, ps, root) = {
        use windows::core::s;
        let source = source(crate::nan_exact::on());
        let vs = crate::host::compile(&source, s!("corner"), s!("vs_5_1"))?;
        let ps = crate::host::compile(&source, s!("present"), s!("ps_5_1"))?;
        // SAFETY: a root signature the compiler serialized.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &ps[..])? };
        (vs, ps, root)
    };
    #[cfg(not(windows))]
    let (vs, ps, root) = {
        use victory_shader::emit::ours;
        let params = [D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                    Num32BitValues: ours::PRESENT_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        }];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        let root = crate::host::own_root(device, &params, flags, "present pass")?;
        (ours::plane_corners_vs(), ours::present_ps(crate::nan_exact::on()), root)
    };
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: blended.into(),
        LogicOpEnable: false.into(),
        SrcBlend: if premultiplied() { D3D12_BLEND_ONE } else { D3D12_BLEND_SRC_ALPHA },
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = format;
    // SAFETY: the description points at live data and never releases its
    // pointer.
    unsafe {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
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
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
        Ok((root, pipeline))
    }
}

/// What the pass draws for one layer.
struct Drawn<'a> {
    texture: &'a ID3D12Resource,
    view: DXGI_FORMAT,
    constants: [u32; 12],
    dest: [f32; 4],
}

/// Whether `layers` need the pass on a `width` by `height` back buffer:
/// not if there is one, shown whole and 1:1 (a copy does that).
pub(crate) fn needed(layers: &[Layer], width: u32, height: u32) -> bool {
    match layers {
        [] => false,
        [one] => {
            // SAFETY: a live resource.
            let d = unsafe { one.texture.GetDesc() };
            !copied_as_is((d.Width as u32, d.Height), one.source, one.place, width, height)
        }
        _ => true,
    }
}

/// Whether one plane, of a texture of `size`, with `source` and `place`
/// as given, shows on a `width` by `height` back buffer exactly as a copy
/// of the texture does (Series X: the whole 1920x1080 picture, the swap
/// chain its size).
pub(crate) fn copied_as_is(size: (u32, u32), source: Option<[i32; 4]>, place: Option<[u32; 4]>, width: u32, height: u32) -> bool {
    let t = texels(source, size.0, size.1);
    size == (width, height) && plain(t, destination(t, place, width, height), width, height)
}

/// Records into `list` the layers drawn into `back` (a `width` by `height`
/// back buffer of `format`, in the present state; left in the
/// render-target state), each layer left in its state. False, with
/// nothing recorded, if the pass cannot draw the first layer (no
/// pipeline, a format or a multisampled texture it does not read): the
/// caller copies instead. Later layers it cannot read are left out.
pub(crate) fn record(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    (width, height, format): (u32, u32, DXGI_FORMAT),
    layers: &[Layer],
) -> bool {
    let Some(pass) = pass() else { return false };
    let mut drawn = Vec::with_capacity(layers.len());
    for (i, l) in layers.iter().enumerate() {
        // SAFETY: a live resource.
        let d = unsafe { l.texture.GetDesc() };
        let (Some(view), 1) = (view_format(d.Format), d.SampleDesc.Count) else {
            if i == 0 {
                return false;
            }
            continue;
        };
        let t = texels(l.source, d.Width as u32, d.Height);
        let dest = destination(t, l.place, width, height);
        let map = mapping(t, dest);
        let mut constants = [0u32; 12];
        for (c, m) in constants[1..9].iter_mut().zip(map) {
            *c = m.to_bits();
        }
        drawn.push(Drawn {
            texture: l.texture,
            view,
            constants,
            dest,
        });
    }
    let Some(first) = pass.pipeline(format, false) else { return false };
    let over = if drawn.len() > 1 { pass.pipeline(format, true) } else { None };
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    // Each texture once; those not readable by pixel shaders made so.
    let mut moved: Vec<(&ID3D12Resource, D3D12_RESOURCE_STATES)> = Vec::new();
    for l in layers {
        let state = D3D12_RESOURCE_STATES(l.state as i32);
        let seen = moved.iter().any(|(t, _)| t.as_raw() == l.texture.as_raw());
        if state.0 & READ.0 == 0 && !seen && drawn.iter().any(|d| d.texture.as_raw() == l.texture.as_raw()) {
            moved.push((l.texture, state));
        }
    }
    let mut to: Vec<_> = moved.iter().map(|(t, s)| transition(t, *s, READ)).collect();
    to.push(transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
    let target = host.rtv(Some(back), None);
    // SAFETY: an open list; live resources; slots of our heap; the pass's
    // objects live as long as the process.
    unsafe {
        list.ResourceBarrier(&to);
        list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        for (i, d) in drawn.iter_mut().enumerate() {
            let (root, pipeline) = match (i, &over) {
                (0, _) => &first,
                (_, Some(over)) => over,
                (_, None) => break,
            };
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: d.view,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            host.device.CreateShaderResourceView(d.texture, Some(&view), cpu);
            d.constants[0] = slot;
            list.SetGraphicsRootSignature(root);
            list.SetPipelineState(pipeline);
            list.SetGraphicsRoot32BitConstants(0, 12, d.constants.as_ptr().cast(), 0);
            #[cfg(windows)]
            list.SetGraphicsRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: pass.gpu + u64::from(slot * pass.step),
                },
            );
            let [l, t, r, b] = d.dest;
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: l,
                TopLeftY: t,
                Width: r - l,
                Height: b - t,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[scissor(d.dest, width, height)]);
            list.DrawInstanced(3, 1, 0, 0);
            // With `VICTORY_NAN_EXACT`: counted for its 5 s line.
            crate::nan_exact::plane_drawn(d.view.0);
        }
        let back_from: Vec<_> = moved.iter().map(|(t, s)| transition(t, READ, *s)).collect();
        if !back_from.is_empty() {
            list.ResourceBarrier(&back_from);
        }
    }
    if drawn.len() > 1 && over.is_some() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let sizes: Vec<_> = drawn
                .iter()
                .map(|d| {
                    // SAFETY: a live resource.
                    let desc = unsafe { d.texture.GetDesc() };
                    (desc.Width, desc.Height, desc.Format.0, d.dest)
                })
                .collect();
            tracing::info!(
                planes = drawn.len(),
                premultiplied = premultiplied(),
                "present planes composed: the later laid over the first into the {width}x{height} window \
                 (width, height, format, destination each): {sizes:?}"
            );
        });
    }
    true
}

/// The pixels a destination covers, inside a `width` by `height` target.
pub(crate) fn scissor(dest: [f32; 4], width: u32, height: u32) -> RECT {
    let [l, t, r, b] = dest;
    let clamp = |v: f32, max: u32| (v.max(0.0) as i64).min(i64::from(max)) as i32;
    RECT {
        left: clamp(l.floor(), width),
        top: clamp(t.floor(), height),
        right: clamp(r.ceil(), width),
        bottom: clamp(b.ceil(), height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(v: [f32; 4]) -> Option<[u32; 4]> {
        Some(v.map(f32::to_bits))
    }

    #[test]
    fn the_switches_read_0_as_off() {
        assert!(switch(None, true));
        assert!(!switch(Some("0"), true));
        assert!(!switch(Some(" 0 "), true));
        assert!(switch(Some("1"), false));
        assert!(switch(Some("yes"), true));
    }

    /// The loading screen's quarter, a rectangle past the texture, an
    /// empty one and none.
    #[test]
    fn source_rectangles_are_clamped_to_the_texture() {
        assert_eq!(texels(Some([0, 0, 960, 540]), 1920, 1080), [0, 0, 960, 540]);
        assert_eq!(texels(Some([-4, 10, 4000, 2000]), 1920, 1080), [0, 10, 1920, 1080]);
        assert_eq!(texels(Some([100, 100, 100, 200]), 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(texels(Some([500, 0, 400, 10]), 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(texels(None, 1920, 1080), [0, 0, 1920, 1080]);
    }

    #[test]
    fn placements_read_as_fractions_only_when_they_are() {
        assert_eq!(fractions(words([0.0, 0.0, 1.0, 1.0])), Some([0.0, 0.0, 1.0, 1.0]));
        assert_eq!(fractions(words([0.25, 0.0, 0.75, 1.0])), Some([0.25, 0.0, 0.75, 1.0]));
        // A hair past the edge is the edge.
        assert_eq!(fractions(words([-0.005, 0.0, 1.005, 1.0])), Some([0.0, 0.0, 1.0, 1.0]));
        // Not fractions: pixels, scale factors, upside down, NaN, none.
        assert_eq!(fractions(Some([0, 0, 1920, 1080])), None);
        assert_eq!(fractions(words([0.0, 0.0, 2.0, 2.0])), None);
        assert_eq!(fractions(words([0.0, 1.0, 1.0, 0.0])), None);
        assert_eq!(fractions(words([0.5, 0.5, 0.5001, 0.6])), None);
        assert_eq!(fractions(Some([0, 0, 1, 1])), None);
        assert_eq!(fractions(words([f32::NAN, 0.0, 1.0, 1.0])), None);
        assert_eq!(fractions(None), None);
    }

    /// The loading screen's quarter fills a 1920x1080 window; a 4:3 source
    /// is pillarboxed, a wide one letterboxed; a placement is followed.
    #[test]
    fn destinations_keep_the_shape_or_follow_the_placement() {
        assert_eq!(destination([0, 0, 960, 540], None, 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(destination([0, 0, 1440, 1080], None, 1920, 1080), [240.0, 0.0, 1680.0, 1080.0]);
        assert_eq!(destination([0, 0, 1920, 800], None, 1920, 1080), [0.0, 140.0, 1920.0, 940.0]);
        assert_eq!(destination([0, 0, 1664, 936], None, 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
        let half = words([0.5, 0.5, 1.0, 1.0]);
        assert_eq!(destination([0, 0, 960, 540], half, 1920, 1080), [960.0, 540.0, 1920.0, 1080.0]);
        // A placement that is not fractions: the shape is kept.
        assert_eq!(destination([0, 0, 960, 540], words([0.0, 0.0, 2.0, 2.0]), 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
    }

    /// Where a window pixel's centre reads the source, in texel centres.
    fn read_at(map: [f32; 8], x: f32, y: f32) -> (f32, f32) {
        let [sx, sy, ox, oy, lx, ly, hx, hy] = map;
        ((x * sx + ox).clamp(lx, hx), (y * sy + oy).clamp(ly, hy))
    }

    #[test]
    fn the_mapping_scales_texel_centres_and_stops_at_the_edges() {
        // 960x540 doubled: pixel 1's centre is a quarter of the way from
        // texel 0 to 1; the corners read the corner texels.
        let map = mapping([0, 0, 960, 540], [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(read_at(map, 0.5, 0.5), (0.0, 0.0));
        assert_eq!(read_at(map, 1.5, 1.5), (0.25, 0.25));
        assert_eq!(read_at(map, 2.5, 2.5), (0.75, 0.75));
        assert_eq!(read_at(map, 1919.5, 1079.5), (959.0, 539.0));
        // 1:1 reads each texel at its centre.
        let map = mapping([0, 0, 1920, 1080], [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(read_at(map, 0.5, 0.5), (0.0, 0.0));
        assert_eq!(read_at(map, 700.5, 300.5), (700.0, 300.0));
        // An offset source into a pillarboxed destination.
        let map = mapping([100, 50, 1540, 1130], [240.0, 0.0, 1680.0, 1080.0]);
        assert_eq!(read_at(map, 240.5, 0.5), (100.0, 50.0));
        assert_eq!(read_at(map, 1679.5, 1079.5), (1539.0, 1129.0));
        // Halved: a pixel's centre falls between two texels.
        let map = mapping([0, 0, 3840, 2160], [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(read_at(map, 0.5, 0.5), (0.5, 0.5));
        assert_eq!(read_at(map, 1919.5, 1079.5), (3838.5, 2158.5));
    }

    #[test]
    fn only_a_whole_texture_shown_1_to_1_is_plain() {
        let full = [0, 0, 1920, 1080];
        assert!(plain(full, destination(full, None, 1920, 1080), 1920, 1080));
        let quarter = [0, 0, 960, 540];
        assert!(!plain(quarter, destination(quarter, None, 1920, 1080), 1920, 1080));
        let half = words([0.0, 0.0, 0.5, 0.5]);
        assert!(!plain(full, destination(full, half, 1920, 1080), 1920, 1080));
    }

    /// Series X's one plane, the whole picture in a swap chain its size,
    /// with or without a whole-window placement: copied as before. Any
    /// other rectangle or a texture of another size takes the pass.
    #[test]
    fn one_whole_plane_is_copied_as_before() {
        let full = Some([0, 0, 1920, 1080]);
        assert!(copied_as_is((1920, 1080), full, None, 1920, 1080));
        assert!(copied_as_is((1920, 1080), None, None, 1920, 1080));
        assert!(copied_as_is((1920, 1080), full, words([0.0, 0.0, 1.0, 1.0]), 1920, 1080));
        // A placement that does not read as fractions is not taken.
        assert!(copied_as_is((1920, 1080), full, Some([0, 0, 1920, 1080]), 1920, 1080));
        assert!(!copied_as_is((1920, 1080), Some([0, 0, 960, 540]), None, 1920, 1080));
        assert!(!copied_as_is((1920, 1080), full, words([0.0, 0.0, 0.5, 0.5]), 1920, 1080));
        assert!(!copied_as_is((3840, 2160), None, None, 1920, 1080));
    }

    /// Series S: the 4K interface over the 1080p game, both filling the
    /// window (no placement, or a whole-window one); each window pixel
    /// averages the 2x2 interface texels under it.
    #[test]
    fn the_interface_plane_fills_the_game_window() {
        let ui = texels(None, 3840, 2160);
        assert_eq!(ui, [0, 0, 3840, 2160]);
        let whole = [0.0, 0.0, 1920.0, 1080.0];
        assert_eq!(destination(ui, None, 1920, 1080), whole);
        assert_eq!(destination(ui, words([0.0, 0.0, 1.0, 1.0]), 1920, 1080), whole);
        assert_eq!(destination(texels(None, 1920, 1080), None, 1920, 1080), whole);
        let map = mapping(ui, whole);
        assert_eq!(read_at(map, 0.5, 0.5), (0.5, 0.5));
        assert_eq!(read_at(map, 100.5, 7.5), (200.5, 14.5));
        // A game plane smaller than the window's texture (dynamic
        // resolution) is scaled up into it.
        let game = texels(Some([0, 0, 1280, 720]), 1920, 1080);
        assert_eq!(destination(game, None, 1920, 1080), whole);
    }

    #[test]
    fn placements_and_blending_switches() {
        assert_eq!(placement(words([0.0, 0.0, 1.0, 1.0])), words([0.0, 0.0, 1.0, 1.0]));
        assert_eq!(placement(None), None);
        // Premultiplied unless asked otherwise.
        assert!(premultiplied_from(None, None));
        assert!(premultiplied_from(Some("premultiplied"), None));
        assert!(premultiplied_from(Some(" Premultiplied "), None));
        assert!(premultiplied_from(None, Some("1")));
        assert!(premultiplied_from(Some("other"), None));
        assert!(!premultiplied_from(Some("straight"), None));
        assert!(!premultiplied_from(Some(" Straight "), Some("1")));
        assert!(!premultiplied_from(None, Some("0")));
        assert!(!premultiplied_from(Some("other"), Some("0")));
        assert!(premultiplied_from(Some("premultiplied"), Some("0")));
    }

    #[test]
    fn scissors_cover_the_destination_inside_the_target() {
        let r = scissor([239.5, 0.0, 1680.2, 1080.0], 1920, 1080);
        assert_eq!((r.left, r.top, r.right, r.bottom), (239, 0, 1681, 1080));
        let r = scissor([-10.0, -5.0, 3000.0, 2000.0], 1920, 1080);
        assert_eq!((r.left, r.top, r.right, r.bottom), (0, 0, 1920, 1080));
    }

    #[test]
    fn presented_formats_are_read_as_their_plain_family() {
        assert_eq!(view_format(DXGI_FORMAT(29)), Some(DXGI_FORMAT(28)));
        assert_eq!(view_format(DXGI_FORMAT(27)), Some(DXGI_FORMAT(28)));
        assert_eq!(view_format(DXGI_FORMAT(91)), Some(DXGI_FORMAT(87)));
        assert_eq!(view_format(DXGI_FORMAT(23)), Some(DXGI_FORMAT(24)));
        assert_eq!(view_format(DXGI_FORMAT(9)), Some(DXGI_FORMAT(10)));
        assert_eq!(view_format(DXGI_FORMAT(71)), None);
    }

    /// The title's arrays are read where they can be, not where they cannot.
    #[test]
    fn title_arrays_are_read_when_readable() {
        let rects = [[0i32, 0, 960, 540], [1, 2, 3, 4]];
        assert_eq!(title_array(rects.as_ptr(), 2), Some(rects.to_vec()));
        assert_eq!(title_array(std::ptr::null::<[i32; 4]>(), 2), None);
        assert_eq!(title_array(rects.as_ptr(), 0), None);
    }
}
