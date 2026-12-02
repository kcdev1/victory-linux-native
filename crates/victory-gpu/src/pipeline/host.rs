//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    /// The formats as the title gave them, before `resource::pc_format`
    /// and `resource::target_format`: each input element's, the render
    /// targets' and the depth buffer's. A recipe ([`GraphicsState::encode`])
    /// keeps these and maps them again when read back, so it holds what the
    /// title asked for and not what one build made of it.
    raw_inputs: Vec<u32>,
    raw_targets: [u32; 8],
    raw_depth_format: u32,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            raw_inputs: Vec::new(),
            raw_targets: [0; 8],
            raw_depth_format: 0,
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// Why [`GraphicsState::guard_func`] gives a pipeline no depth test before
/// its pixel program's memory writes (the draw's counter sorts draws by
/// these, `crate::draw::GuardOutcome`).
pub(crate) const GUARD_TEST_OFF: &str = "the pipeline's depth test is off";
/// See [`GUARD_TEST_OFF`].
pub(crate) const GUARD_WRITES_DEPTH: &str = "the pipeline writes depth";
/// See [`GUARD_TEST_OFF`].
pub(crate) const GUARD_STENCIL: &str = "the pipeline tests stencil";
/// See [`GUARD_TEST_OFF`].
pub(crate) const GUARD_BIAS: &str = "the pipeline biases depth";
/// See [`GUARD_TEST_OFF`].
pub(crate) const GUARD_FUNC: &str = "the pipeline's depth function is not one of D3D12's";
/// See [`GUARD_TEST_OFF`].
pub(crate) const GUARD_COMPUTE: &str = "a compute pipeline";

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.raw_inputs = elements.iter().map(|e| e.Format.0 as u32).collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    self.raw_targets = self.targets.RTFormats.map(|f| f.0 as u32);
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.raw_depth_format = f;
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    /// The version of [`GraphicsState::encode`]'s bytes: raised whenever a
    /// field is added or the encoding changes (a recipe file of another
    /// version is not read).
    pub(crate) const VERSION: u32 = 1;

    /// Writes the state to `out` for a recipe (`super::recipe`): field by
    /// field in a fixed order, each as D3D12's integer value (floats by
    /// their bits, little-endian), the formats as the title gave them. No
    /// padding byte is written: the title's subobjects are copied whole,
    /// with whatever their padding held (after `RenderTargetWriteMask`,
    /// after the two stencil masks), and two states that differ only there
    /// encode the same.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        use super::recipe::put;
        // Every field by name: one added to the state does not build here
        // until it is written below (and read back in `decode`, with
        // `VERSION` raised). A field left out would give a prebuilt
        // pipeline another key than the title's, or another pipeline.
        // The mapped formats (`targets`' formats, `depth_format`, the
        // elements' formats) are written as the raw ones they come from.
        let GraphicsState {
            blend: _,
            sample_mask: _,
            rasterizer: _,
            depth: _,
            depth_bounds: _,
            inputs: _,
            names: _,
            strip_cut: _,
            topology: _,
            targets: _,
            depth_format: _,
            samples: _,
            raw_inputs: _,
            raw_targets: _,
            raw_depth_format: _,
        } = self;
        let b = &self.blend;
        put(out, b.AlphaToCoverageEnable.0 as u32);
        put(out, b.IndependentBlendEnable.0 as u32);
        for t in &b.RenderTarget {
            for v in [
                t.BlendEnable.0,
                t.LogicOpEnable.0,
                t.SrcBlend.0,
                t.DestBlend.0,
                t.BlendOp.0,
                t.SrcBlendAlpha.0,
                t.DestBlendAlpha.0,
                t.BlendOpAlpha.0,
                t.LogicOp.0,
            ] {
                put(out, v as u32);
            }
            out.push(t.RenderTargetWriteMask);
        }
        put(out, self.sample_mask);
        let r = &self.rasterizer;
        put(out, r.FillMode.0 as u32);
        put(out, r.CullMode.0 as u32);
        put(out, r.FrontCounterClockwise.0 as u32);
        put(out, r.DepthBias as u32);
        put(out, r.DepthBiasClamp.to_bits());
        put(out, r.SlopeScaledDepthBias.to_bits());
        put(out, r.DepthClipEnable.0 as u32);
        put(out, r.MultisampleEnable.0 as u32);
        put(out, r.AntialiasedLineEnable.0 as u32);
        put(out, r.ForcedSampleCount);
        put(out, r.ConservativeRaster.0 as u32);
        let d = &self.depth;
        put(out, d.DepthEnable.0 as u32);
        put(out, d.DepthWriteMask.0 as u32);
        put(out, d.DepthFunc.0 as u32);
        put(out, d.StencilEnable.0 as u32);
        out.push(d.StencilReadMask);
        out.push(d.StencilWriteMask);
        for face in [&d.FrontFace, &d.BackFace] {
            put(out, face.StencilFailOp.0 as u32);
            put(out, face.StencilDepthFailOp.0 as u32);
            put(out, face.StencilPassOp.0 as u32);
            put(out, face.StencilFunc.0 as u32);
        }
        out.push(self.depth_bounds.into());
        put(out, self.inputs.len() as u32);
        for ((e, name), &format) in self.inputs.iter().zip(&self.names).zip(&self.raw_inputs) {
            let name = name.as_bytes();
            put(out, name.len() as u32);
            out.extend_from_slice(name);
            put(out, e.SemanticIndex);
            put(out, format);
            put(out, e.InputSlot);
            put(out, e.AlignedByteOffset);
            put(out, e.InputSlotClass.0 as u32);
            put(out, e.InstanceDataStepRate);
        }
        put(out, self.strip_cut.0 as u32);
        put(out, self.topology.0 as u32);
        put(out, self.targets.NumRenderTargets);
        for &f in &self.raw_targets {
            put(out, f);
        }
        put(out, self.raw_depth_format);
        put(out, self.samples.Count);
        put(out, self.samples.Quality);
    }

    /// The state [`GraphicsState::encode`] wrote, the formats mapped again
    /// as [`GraphicsState::read`] maps them and the input elements' names
    /// its own; `None` for bytes it did not write (short, too long, a
    /// name with a zero byte in it).
    pub(crate) fn decode(bytes: &[u8]) -> Option<GraphicsState> {
        use crate::resource::{pc_format, target_format};
        use windows::core::BOOL;
        let r = &mut super::recipe::Reader(bytes);
        let mut g = GraphicsState::default();
        let b = &mut g.blend;
        b.AlphaToCoverageEnable = BOOL(r.i32()?);
        b.IndependentBlendEnable = BOOL(r.i32()?);
        for t in &mut b.RenderTarget {
            t.BlendEnable = BOOL(r.i32()?);
            t.LogicOpEnable = BOOL(r.i32()?);
            t.SrcBlend = D3D12_BLEND(r.i32()?);
            t.DestBlend = D3D12_BLEND(r.i32()?);
            t.BlendOp = D3D12_BLEND_OP(r.i32()?);
            t.SrcBlendAlpha = D3D12_BLEND(r.i32()?);
            t.DestBlendAlpha = D3D12_BLEND(r.i32()?);
            t.BlendOpAlpha = D3D12_BLEND_OP(r.i32()?);
            t.LogicOp = D3D12_LOGIC_OP(r.i32()?);
            t.RenderTargetWriteMask = r.u8()?;
        }
        g.sample_mask = r.u32()?;
        let ra = &mut g.rasterizer;
        ra.FillMode = D3D12_FILL_MODE(r.i32()?);
        ra.CullMode = D3D12_CULL_MODE(r.i32()?);
        ra.FrontCounterClockwise = BOOL(r.i32()?);
        ra.DepthBias = r.i32()?;
        ra.DepthBiasClamp = f32::from_bits(r.u32()?);
        ra.SlopeScaledDepthBias = f32::from_bits(r.u32()?);
        ra.DepthClipEnable = BOOL(r.i32()?);
        ra.MultisampleEnable = BOOL(r.i32()?);
        ra.AntialiasedLineEnable = BOOL(r.i32()?);
        ra.ForcedSampleCount = r.u32()?;
        ra.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE(r.i32()?);
        let d = &mut g.depth;
        d.DepthEnable = BOOL(r.i32()?);
        d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK(r.i32()?);
        d.DepthFunc = D3D12_COMPARISON_FUNC(r.i32()?);
        d.StencilEnable = BOOL(r.i32()?);
        d.StencilReadMask = r.u8()?;
        d.StencilWriteMask = r.u8()?;
        for face in [&mut d.FrontFace, &mut d.BackFace] {
            face.StencilFailOp = D3D12_STENCIL_OP(r.i32()?);
            face.StencilDepthFailOp = D3D12_STENCIL_OP(r.i32()?);
            face.StencilPassOp = D3D12_STENCIL_OP(r.i32()?);
            face.StencilFunc = D3D12_COMPARISON_FUNC(r.i32()?);
        }
        g.depth_bounds = match r.u8()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        // Each element takes 28 bytes or more: no count past what is left.
        let count = r.u32()? as usize;
        if count > r.0.len() / 28 {
            return None;
        }
        let mut elements = Vec::with_capacity(count);
        for _ in 0..count {
            let len = r.u32()? as usize;
            g.names.push(CString::new(r.bytes(len)?).ok()?);
            let index = r.u32()?;
            let format = r.u32()?;
            g.raw_inputs.push(format);
            elements.push(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR::null(),
                SemanticIndex: index,
                Format: DXGI_FORMAT(pc_format(format) as i32),
                InputSlot: r.u32()?,
                AlignedByteOffset: r.u32()?,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(r.i32()?),
                InstanceDataStepRate: r.u32()?,
            });
        }
        g.inputs = elements
            .into_iter()
            .zip(&g.names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..e
            })
            .collect();
        g.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(r.i32()?);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(r.i32()?);
        g.targets.NumRenderTargets = r.u32()?;
        for f in &mut g.raw_targets {
            *f = r.u32()?;
        }
        g.targets.RTFormats =
            g.raw_targets.map(|f| DXGI_FORMAT(target_format(pc_format(f)) as i32));
        g.raw_depth_format = r.u32()?;
        g.depth_format = DXGI_FORMAT(pc_format(g.raw_depth_format) as i32);
        g.samples = DXGI_SAMPLE_DESC {
            Count: r.u32()?,
            Quality: r.u32()?,
        };
        r.0.is_empty().then_some(g)
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The depth function a pixel program's memory writes can repeat on
    /// their own (`victory_shader::emit::USER_DEPTH_FAIL`), or why they
    /// cannot. Only a plain depth test qualifies: one that writes no depth
    /// (the program would test against what this very draw wrote), with no
    /// stencil test (the program cannot repeat it) and no depth bias (the
    /// host tests the biased depth, the program has only `SV_Position.z`).
    pub(crate) fn guard_func(&self) -> Result<u32, &'static str> {
        let (d, r) = (&self.depth, &self.rasterizer);
        if !d.DepthEnable.as_bool() {
            return Err(GUARD_TEST_OFF);
        }
        if d.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO {
            return Err(GUARD_WRITES_DEPTH);
        }
        if d.StencilEnable.as_bool() {
            return Err(GUARD_STENCIL);
        }
        if r.DepthBias != 0 || r.SlopeScaledDepthBias != 0.0 {
            return Err(GUARD_BIAS);
        }
        match d.DepthFunc.0 {
            f @ 1..=8 => Ok(f as u32),
            _ => Err(GUARD_FUNC),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// The kind of a translation's root view (`b<n>`, `t<n>`, `u<n>` in
/// `ROOT_CBV_SPACE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    Cbv,
    Srv,
    Uav,
}

/// A root view of ours, not the title's: always a root descriptor in the
/// root signature [`bindings`] makes, and set as one by the binder
/// (`crate::draw`). Both ask [`ours`], so they agree on every slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ours {
    /// `t<SLOT_TLAS + k>`: the host top level of view `k`
    /// (`crate::host_rt_probes`).
    Tlas(u8),
    /// `t<SLOT_GEORECORD + j>`: the geometry record of the top level of
    /// view `k` = `GEORECORD_VIEWS.start + j` (`crate::host_rt::georecord_for`,
    /// `VICTORY_HOST_RT_GEORECORD=1`); holds `k`.
    Georecord(u8),
    /// `t<SLOT_MEMORY>`: the directory of title memory by address.
    Memory,
    /// `t<SLOT_STRIDES>`: the table of strides.
    Strides,
    /// `t<SLOT_VIEW_KINDS>`: the same table, read for view kinds.
    ViewKinds,
    /// `u<SLOT_SEEN>` with texture feedback on (`crate::feedback`).
    Seen,
    /// `u<SLOT_HITS>`: the spliced probe tracer's hits.
    Hits,
    /// `u<SLOT_FAULTS>`: the fault notes of title memory.
    Faults,
}

/// Which of [`Ours`] the root view `slot` of `kind` is (none: the title's),
/// with texture feedback on or off (`feedback`, `crate::feedback::on`).
pub(crate) fn ours(slot: u8, kind: ViewKind, feedback: bool) -> Option<Ours> {
    use victory_shader::emit::{
        GEORECORD_VIEWS, HOST_TLAS_VIEWS, SLOT_FAULTS, SLOT_GEORECORD, SLOT_HITS, SLOT_MEMORY, SLOT_SEEN,
        SLOT_STRIDES, SLOT_TLAS, SLOT_VIEW_KINDS,
    };
    match kind {
        ViewKind::Cbv => None,
        ViewKind::Uav => match slot {
            SLOT_SEEN if feedback => Some(Ours::Seen),
            SLOT_HITS => Some(Ours::Hits),
            SLOT_FAULTS => Some(Ours::Faults),
            _ => None,
        },
        ViewKind::Srv => match slot {
            SLOT_STRIDES => Some(Ours::Strides),
            SLOT_VIEW_KINDS => Some(Ours::ViewKinds),
            SLOT_MEMORY => Some(Ours::Memory),
            _ if (SLOT_TLAS..SLOT_TLAS + HOST_TLAS_VIEWS).contains(&slot) => Some(Ours::Tlas(slot - SLOT_TLAS)),
            _ if (SLOT_GEORECORD..SLOT_GEORECORD + (GEORECORD_VIEWS.end - GEORECORD_VIEWS.start)).contains(&slot) => {
                Some(Ours::Georecord(GEORECORD_VIEWS.start + (slot - SLOT_GEORECORD)))
            }
            _ => None,
        },
    }
}

/// Whether the root view `slot` of `kind` is a one-view descriptor table
/// (else a root descriptor): the title's SRVs and UAVs with
/// [`bounded_root_srvs`] (`bounded`), never ours ([`ours`]) or a CBV. The
/// root signature ([`bindings`]) and the binder (`crate::draw`) both
/// follow it: the binder sets a root descriptor exactly where this is
/// false.
pub(crate) fn tabled(slot: u8, kind: ViewKind, bounded: bool, feedback: bool) -> bool {
    kind != ViewKind::Cbv && bounded && ours(slot, kind, feedback).is_none()
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The depth function its pixel program's memory writes can repeat,
    /// or why they cannot ([`GraphicsState::guard_func`]; compute: never).
    pub(crate) guard_func: Result<u32, &'static str>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
/// Host pipelines not made because a program's thread group is one the API
/// does not allow ([`shape_unfit`]), in all.
static SHAPES_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SHAPES_REFUSED`] (in all, not taken).
pub(crate) fn shapes_refused() -> u64 {
    SHAPES_REFUSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Compute and mesh host pipelines made although their thread group could
/// not be read from the container ([`psv_threads`] none), so
/// [`shape_unfit`] never saw it, in all. Xid 13's
/// `SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO` is about the thread group (run
/// xr, launch guard on); this counter says whether such a pipeline was
/// made at all (it must be 0).
static SHAPES_UNREAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SHAPES_UNREAD`] (in all, not taken).
pub(crate) fn shapes_unread() -> u64 {
    SHAPES_UNREAD.load(std::sync::atomic::Ordering::Relaxed)
}

/// The thread group (`numthreads`) a DXIL container's runtime info says,
/// from PSV0 runtime info version 2 on (the size at least 48 bytes), as our
/// translations write it beside the same numbers in the DXIL metadata;
/// none when it has no such part.
pub(crate) fn psv_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = victory_shader::Container::parse(container).ok()?;
    let d = c.part(victory_shader::FourCC::PSV0)?.data;
    let word = |at: usize| d.get(at..at + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
    if word(0)? < 48 {
        return None;
    }
    Some([word(4 + 36)?, word(4 + 40)?, word(4 + 44)?])
}

/// Why a compute (or, with `mesh`, a mesh) program's thread group of
/// `threads` is one D3D12 does not allow, none if it is allowed: a zero
/// dimension, or for compute past 1,024 in x or y, 64 in z or 1,024 in all
/// (`D3D12_CS_THREAD_GROUP_MAX_*`), for mesh past 128 in all
/// (`D3D12_MS_THREAD_GROUP_MAX_THREAD_COUNT`). The card checks the same
/// when it schedules a launch (Xid 13 `SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO`,
/// `SKEDCHECK11_TOTAL_THREADS`); vkd3d-proton does not.
pub(crate) fn shape_unfit(threads: [u32; 3], mesh: bool) -> Option<&'static str> {
    // Saturating: three u32 can pass u64 (and a debug build would panic).
    let all = threads.iter().fold(1u64, |all, &n| all.saturating_mul(u64::from(n)));
    if threads.contains(&0) {
        Some("a thread group with a zero dimension")
    } else if mesh && all > 128 {
        Some("a mesh thread group past 128 threads")
    } else if !mesh && (threads[0] > 1024 || threads[1] > 1024 || threads[2] > 64 || all > 1024) {
        Some("a compute thread group past 1024 threads, 1024 in x or y or 64 in z")
    } else {
        None
    }
}

fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

/// The stages of a host pipeline ([`stages_of`]), whether it is a compute
/// pipeline, and whether a mesh pipeline.
type Picked<'a> = (Vec<(&'a Arc<Shader>, D3D12_SHADER_VISIBILITY)>, bool, bool);

/// The stages a host pipeline is made of, each with the visibility of its
/// bindings: the compute stage, or the vertex or mesh stage then the pixel
/// stage. Why there is none for these shaders.
fn stages_of(shaders: &[Arc<Shader>]) -> Result<Picked<'_>, &'static str> {
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    let compute = match shaders {
        [cs] if cs.stage == "compute" => Some(cs),
        _ => None,
    };
    if compute.is_none()
        && shaders
            .iter()
            .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
    {
        return Err("only vertex, mesh, pixel and compute stages are translated");
    }
    let mesh = find("mesh");
    let stages = if let Some(cs) = compute {
        vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
    } else {
        let first = match (mesh, find("vertex")) {
            (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
            (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (None, None) => return Err("no vertex or mesh shader"),
        };
        let mut stages = vec![first];
        stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
        stages
    };
    Ok((stages, compute.is_some(), mesh.is_some()))
}

/// The root signature the translated shaders' bindings define, and where
/// each stage's bindings go in it.
struct Bindings {
    params: Vec<D3D12_ROOT_PARAMETER1>,
    /// The ranges table parameters point at, alive until the root
    /// signature is made; boxed so that they stay where they are while
    /// the list grows.
    #[allow(clippy::vec_box)]
    ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    bound: Vec<Stage>,
}

/// The [`Bindings`] of `stages` ([`stages_of`]), each translated; `None`
/// if one is not.
fn bindings(stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY)]) -> Option<Bindings> {
    bindings_with(stages, bounded_root_srvs(), crate::feedback::on())
}

/// [`bindings`] with [`bounded_root_srvs`] (`bounded`) and texture
/// feedback (`feedback`) as given.
fn bindings_with(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY)],
    bounded: bool,
    feedback: bool,
) -> Option<Bindings> {
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
    let mut samplers = Vec::new();
    let mut bound = Vec::new();
    // Texture feedback's bits (`crate::feedback`, with
    // `VICTORY_TEXTURE_FEEDBACK` only): one root UAV every stage sees,
    // made for the first stage that marks and shared by the others. The
    // root signature's budget is the pipeline's, so a parameter per
    // stage could refuse it where one does not (2 dwords in all).
    let mut seen: Option<u32> = None;
    for &(shader, visibility) in stages {
        let t = &shader.translated()?.host;
        let mut stage = Stage {
            shader: shader.clone(),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            stage.user_data = Some((params.len() as u32, dwords));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: dwords,
                    },
                },
                ShaderVisibility: visibility,
            });
        }
        for (slots, view, kind, out) in [
            (
                &t.root_cbvs,
                ViewKind::Cbv,
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &mut stage.root_cbvs,
            ),
            (
                &t.root_srvs,
                ViewKind::Srv,
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &mut stage.root_srvs,
            ),
            (
                &t.root_uavs,
                ViewKind::Uav,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &mut stage.root_uavs,
            ),
        ] {
            for &slot in slots {
                let uav = view == ViewKind::Uav;
                if ours(slot, view, feedback) == Some(Ours::Seen) {
                    let param = match seen {
                        Some(param) => param,
                        None => {
                            let param = params.len() as u32;
                            params.push(D3D12_ROOT_PARAMETER1 {
                                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                        ShaderRegister: u32::from(slot),
                                        RegisterSpace: ROOT_CBV_SPACE,
                                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                    },
                                },
                                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                            });
                            seen = Some(param);
                            param
                        }
                    };
                    out.push((slot, param));
                    continue;
                }
                // Ours, not the title's ([`ours`]: the table of strides,
                // also read for view kinds, the directory of title memory
                // by address and its fault notes, host top levels and
                // their geometry records, the probe tracer's hits), stay
                // root descriptors, which the binder sets as such.
                if tabled(slot, view, bounded, feedback) {
                    // A one-view table: the view's size bounds the
                    // reads (and a root UAV's writes), which a root
                    // descriptor leaves unbounded.
                    // (Our own table of strides stays a descriptor.)
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    continue;
                }
                out.push((slot, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
        }
        for (n, s) in t.static_samplers.iter().enumerate() {
            samplers.push(static_sampler(s, n as u32, visibility));
        }
        bound.push(stage);
    }
    Some(Bindings {
        params,
        ranges,
        samplers,
        bound,
    })
}

/// The root signature's static sampler for a translation's immediate
/// sampler `s`, `s<register>` of a stage of `visibility`.
pub(super) fn static_sampler(
    s: &victory_shader::emit::StaticSampler,
    register: u32,
    visibility: D3D12_SHADER_VISIBILITY,
) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s.filter as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
        MipLODBias: s.mip_lod_bias,
        MaxAnisotropy: s.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
        MinLOD: s.min_lod,
        MaxLOD: s.max_lod,
        ShaderRegister: register,
        RegisterSpace: SAMPLER_SPACE,
        ShaderVisibility: visibility,
    }
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        crate::host::ending_guard(victory_loader::ending::Site::Pipelines);
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let (stages, compute, mesh) = match stages_of(shaders) {
            Ok(picked) => picked,
            Err(reason) => return refuse(reason, shaders),
        };
        if mesh && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        // The program that sets the thread group: the compute or the mesh
        // stage, first in `stages`.
        if compute || mesh {
            let threads = stages.first().and_then(|(s, _)| s.translated()).and_then(|t| psv_threads(&t.host.dxil));
            if threads.is_none() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(?shaders, "a host pipeline whose thread group could not be read (said once)"));
                SHAPES_UNREAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(why) = threads.and_then(|t| shape_unfit(t, mesh)) {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let guard = crate::indirect::launch_guard();
                SHAPES_REFUSED.fetch_add(u64::from(guard), std::sync::atomic::Ordering::Relaxed);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                    tracing::warn!(
                        ?threads,
                        ?shaders,
                        made = !guard,
                        "a host pipeline with {why}, which D3D12 does not allow (VICTORY_LAUNCH_GUARD; said for the first 32)"
                    );
                }
                if guard {
                    return None;
                }
            }
        }
        let host = host()?;
        let Bindings {
            params,
            ranges: _ranges,
            samplers,
            bound,
        } = bindings(&stages)?;
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            // `VICTORY_SAMPLER_ORDER=1`: a sampler first met in a pipeline
            // made goes at the end of the sampler pass's file
            // (`super::samplers`); one refused is not kept.
            super::samplers::note(&samplers);
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                guard_func: Err(GUARD_COMPUTE),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.describe();
        if mesh {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, depth_bounds, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            super::samplers::note(&samplers);
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state,
                guard_func: g.guard_func(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        super::samplers::note(&samplers);
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            guard_func: g.guard_func(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// A host pipeline as far as it is known without the host device
/// ([`describe_offline`]).
pub(super) struct Described {
    /// `compute`, `graphics` or `mesh`.
    pub(super) kind: &'static str,
    /// The bytes of its root signature as the host serialised it; 0 when
    /// it was not serialised.
    pub(super) root_bytes: usize,
}

/// What [`HostPipeline::new`] would make of `shaders` with the state `g`,
/// without the host device, for an offline check (`super::recipe`): the
/// stages it takes, their translations, which must be known already
/// ([`Shader::translation_known`]: none is made here), and the root
/// signature they define, serialised by the host's library with `roots`.
/// No pipeline is made, and what only the device decides is not checked:
/// mesh and depth-bounds support, and the pipeline's own creation. Why
/// there would be none.
pub(super) fn describe_offline(
    shaders: &[Arc<Shader>],
    g: Option<&GraphicsState>,
    roots: bool,
) -> Result<Described, String> {
    let (stages, compute, mesh) = stages_of(shaders)?;
    for (s, _) in &stages {
        if !s.translation_known() {
            return Err(format!("{s:?}: translation not looked up"));
        }
        if s.translated().is_none() {
            return Err("a shader does not translate".to_owned());
        }
    }
    let b = bindings(&stages).ok_or("a shader does not translate")?;
    let root_bytes = if roots {
        serialized_root(&b.params, &b.samplers, compute)
            .map_err(|e| format!("host root signature refused: {}", e.message()))?
            .len()
    } else {
        0
    };
    if !compute && g.is_none() {
        return Err("graphics state not kept (plain description)".to_owned());
    }
    Ok(Described {
        kind: if compute {
            "compute"
        } else if mesh {
            "mesh"
        } else {
            "graphics"
        },
        root_bytes,
    })
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

pub(super) fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let bytes = serialized_root(params, samplers, compute)?;
    // SAFETY: a root signature the host serialised.
    Ok((unsafe { device.CreateRootSignature(0, &bytes) }?, bytes))
}

/// The root signature of `params` and `samplers` as the host serialises
/// it (no device needed; on Linux vkd3d-proton's library is).
fn serialized_root(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<Vec<u8>> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        #[cfg(windows)]
        let serialized = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error));
        // vkd3d-proton's export (`Option<ID3DBlob>` is a nullable pointer).
        #[cfg(not(windows))]
        let serialized = windows::core::HRESULT(
            victory_shader::hostlib::serialize_versioned_root_signature(
                (&raw const desc).cast(),
                (&raw mut blob).cast(),
                (&raw mut error).cast(),
            )
            .map_err(|e| {
                tracing::warn!("{e}");
                windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)
            })?,
        )
        .ok();
        if let Err(e) = serialized {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        Ok(std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The thread group our emitter writes is read back from its runtime
    /// info: the card compare's 64 by 1 by 1, the ambient pass's 8 by 8 by
    /// 1; a pixel shader's is all zeros (never judged: not compute or
    /// mesh); bytes that are no container give none.
    #[test]
    fn the_thread_group_is_read_from_the_runtime_info() {
        assert_eq!(psv_threads(&victory_shader::emit::ours::card_compare_cs()), Some([64, 1, 1]));
        let group = victory_shader::emit::ours::AMBIENT_GROUP;
        assert_eq!(psv_threads(&victory_shader::emit::ours::ambient_cs(false, false)), Some([group, group, 1]));
        assert_eq!(psv_threads(&victory_shader::emit::ours::present_ps(false)), Some([0, 0, 0]));
        assert_eq!(psv_threads(b"not a container"), None);
    }

    /// Every spliced program's root views with all `VICTORY_HOST_RT_*`
    /// switches on, the geometry records on and the reflection tracer
    /// spliced (`VICTORY_HOST_RT_REFLECT=shadows,rays-lane`), beside ours and
    /// the title's, alone and as the pixel stage of a mesh pipeline: each
    /// root descriptor the binder sets (`crate::draw`, where [`tabled`] is
    /// false) is a root CBV, SRV or UAV parameter of that root signature,
    /// of its kind and register, and each one-view table it fills is a
    /// table; programs without the top levels or records get no such bind.
    /// With bounded root SRVs and texture feedback on or off. The records
    /// t244-t246 were one-view tables the binder set as root SRVs: vkd3d's
    /// `root_signature_get_root_descriptor` assertion at the first scene.
    #[test]
    fn the_binder_sets_root_descriptors_only_on_root_descriptor_parameters() {
        use crate::pipeline::tests::with_roots;
        use victory_shader::emit::{
            GEORECORD_VIEWS, SLOT_FAULTS, SLOT_GEORECORD, SLOT_HITS, SLOT_MEMORY, SLOT_SEEN, SLOT_STRIDES, SLOT_TLAS,
            SLOT_VIEW_KINDS,
        };
        use victory_shader::splice;
        let rays = &splice::reflect::RAYS_PROGRAM;
        // The records are the reflection tracer's views, all of them.
        assert_eq!(rays.first_view, GEORECORD_VIEWS.start);
        assert_eq!(usize::from(GEORECORD_VIEWS.end - GEORECORD_VIEWS.start), rays.tlas.len());
        let (title_cbvs, title_srvs, title_uavs) = (vec![0u8, 1, 5], vec![2u8, 3, 7], vec![4u8, 6]);
        let ours_srvs = [SLOT_MEMORY, SLOT_STRIDES, SLOT_VIEW_KINDS];
        let ours_uavs = [SLOT_FAULTS, SLOT_HITS, SLOT_SEEN];
        // (name, its host views k, whether it has the records)
        let mut programs: Vec<(&str, Vec<u8>, bool)> = splice::PROGRAMS
            .iter()
            .map(|p| {
                let views = (p.first_view..p.first_view + p.tlas.len() as u8).collect();
                (p.hash, views, std::ptr::eq(*p, rays))
            })
            .collect();
        programs.push(("the title's", Vec::new(), false));
        let (all, ms, ps) = (D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL);
        let mut records_bound = 0;
        for (bounded, feedback) in [(true, false), (true, true), (false, false), (false, true)] {
            for (name, views, records) in &programs {
                let mut srvs = title_srvs.clone();
                srvs.extend(ours_srvs);
                srvs.extend(views.iter().map(|k| SLOT_TLAS + k));
                if *records {
                    srvs.extend(GEORECORD_VIEWS.map(|k| SLOT_GEORECORD + (k - GEORECORD_VIEWS.start)));
                }
                let mut uavs = title_uavs.clone();
                uavs.extend(ours_uavs);
                let spliced = with_roots(title_cbvs.clone(), srvs, uavs);
                let plain = with_roots(title_cbvs.clone(), title_srvs.clone(), title_uavs.clone());
                for (stages, at) in [(vec![(&spliced, all)], 0), (vec![(&plain, ms), (&spliced, ps)], 1)] {
                    let b = bindings_with(&stages, bounded, feedback).expect("translated");
                    for (n, stage) in b.bound.iter().enumerate() {
                        let mut host = Vec::new();
                        for (list, kind, want) in [
                            (&stage.root_cbvs, ViewKind::Cbv, D3D12_ROOT_PARAMETER_TYPE_CBV),
                            (&stage.root_srvs, ViewKind::Srv, D3D12_ROOT_PARAMETER_TYPE_SRV),
                            (&stage.root_uavs, ViewKind::Uav, D3D12_ROOT_PARAMETER_TYPE_UAV),
                        ] {
                            for &(slot, param) in list {
                                let what = format!("{name} stage {n} {kind:?} {slot} bounded {bounded} feedback {feedback}");
                                let p = &b.params[param as usize];
                                if tabled(slot, kind, bounded, feedback) {
                                    assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, "{what}");
                                    // SAFETY: a table's parameter, its one range alive in `b`.
                                    let range = unsafe { &*p.Anonymous.DescriptorTable.pDescriptorRanges };
                                    assert_eq!(range.BaseShaderRegister, u32::from(slot), "{what}");
                                } else {
                                    // A root descriptor the binder sets: a root
                                    // descriptor parameter of its kind.
                                    assert_eq!(p.ParameterType, want, "{what}");
                                    // SAFETY: a root descriptor's parameter.
                                    let register = unsafe { p.Anonymous.Descriptor.ShaderRegister };
                                    assert_eq!(register, u32::from(slot), "{what}");
                                }
                                match ours(slot, kind, feedback) {
                                    Some(Ours::Tlas(k)) => host.push((false, k)),
                                    Some(Ours::Georecord(k)) => host.push((true, k)),
                                    _ => {}
                                }
                            }
                        }
                        host.sort_unstable();
                        let mut want: Vec<(bool, u8)> = Vec::new();
                        if n == at {
                            want.extend(views.iter().map(|&k| (false, k)));
                            if *records {
                                want.extend(GEORECORD_VIEWS.map(|k| (true, k)));
                            }
                        }
                        want.sort_unstable();
                        assert_eq!(host, want, "{name} stage {n}: the host top levels and records bound");
                        records_bound += host.iter().filter(|h| h.0).count();
                    }
                }
            }
        }
        // The reflection tracer's three records, per switch pair and pipeline.
        assert_eq!(records_bound, 3 * 4 * 2);
    }

    /// A thread group with a zero dimension, or more threads than D3D12
    /// allows (compute 1,024 in all, 1,024 in x or y, 64 in z; mesh 128 in
    /// all), is unfit; the title's and ours are not.
    #[test]
    fn thread_groups_the_api_does_not_allow_are_unfit() {
        for ok in [[64, 1, 1], [8, 8, 1], [16, 9, 1], [1024, 1, 1], [1, 1024, 1], [16, 1, 64], [32, 32, 1]] {
            assert_eq!(shape_unfit(ok, false), None, "{ok:?}");
        }
        for bad in [[0, 1, 1], [64, 0, 1], [8, 8, 0], [1025, 1, 1], [1, 1, 65], [64, 32, 1], [u32::MAX, u32::MAX, 2]] {
            assert!(shape_unfit(bad, false).is_some(), "{bad:?}");
        }
        assert_eq!(shape_unfit([128, 1, 1], true), None);
        assert_eq!(shape_unfit([32, 1, 1], true), None);
        assert!(shape_unfit([0, 1, 1], true).is_some());
        assert!(shape_unfit([129, 1, 1], true).is_some());
        assert!(shape_unfit([64, 2, 2], true).is_some());
    }

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    /// A root signature lists its static samplers in one order however its
    /// pipeline comes to be made (tools/driver-cold-starts-2026-11-27.md:
    /// an order that changed from run to run would have explained the
    /// driver's new keys): the same pipelines' bindings built 100 times,
    /// from shaders made anew in a shuffled order, visited in a shuffled
    /// order on 8 threads, give the same bytes. Each stage's samplers keep
    /// their translation's order (`s<n>` is the code's), stages theirs. With
    /// the host's library (on Linux vkd3d-proton at VICTORY_VKD3D) the
    /// serialised root signatures are compared too.
    #[test]
    fn root_signatures_list_their_samplers_in_one_order() {
        use crate::pipeline::tests::{shuffled, with_samplers};
        let words: [[u32; 4]; 6] = [
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x3088, 0x0054_0100, 0x1400_0080, 0x8000_0000],
            [0x369E, 0x00FF_F000, 0x18F0_3E00, 0x8000_0000],
            [0x3006, 0x00FF_F000, 0x1450_0000, 0x4000_0000],
            [0x2000_3003, 0x00FF_F000, 0x1850_0000, 0x8000_0000],
        ];
        let (vs, ps, all) = (D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL, D3D12_SHADER_VISIBILITY_ALL);
        // Per pipeline: its stages, by the samplers of each (indices into
        // `words`) and visibility.
        let pipelines: Vec<Vec<(Vec<usize>, D3D12_SHADER_VISIBILITY)>> = vec![
            vec![(vec![0, 1, 2], all)],
            vec![(vec![2, 1, 0], all)],
            vec![(vec![3, 1], vs), (vec![1, 4, 5, 0], ps)],
            vec![(vec![5], vs), (vec![5, 2], ps)],
            vec![(vec![], vs), (vec![4, 3, 2, 1, 0, 5], ps)],
            vec![(vec![0], all)],
        ];
        let roots = cfg!(windows) || victory_shader::hostlib::d3d12().is_ok();
        if !roots {
            eprintln!("no host library here; the sampler arrays are compared, not the serialised root signatures");
        }
        let bytes_of = |stages: &[(Arc<Shader>, D3D12_SHADER_VISIBILITY)]| -> Vec<u8> {
            let refs: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY)> = stages.iter().map(|(s, v)| (s, *v)).collect();
            let b = bindings(&refs).expect("translated");
            let n = std::mem::size_of_val(&b.samplers[..]);
            // SAFETY: plain integers and floats, no padding (13 words).
            let mut out = unsafe { std::slice::from_raw_parts(b.samplers.as_ptr().cast::<u8>(), n) }.to_vec();
            if roots {
                out.extend(serialized_root(&b.params, &b.samplers, refs.len() == 1).expect("serialised"));
            }
            out
        };
        let made = |seed: u64| -> Vec<Vec<(Arc<Shader>, D3D12_SHADER_VISIBILITY)>> {
            let mut made: Vec<Option<Vec<_>>> = vec![None; pipelines.len()];
            for p in shuffled(pipelines.len(), seed) {
                made[p] = Some(
                    pipelines[p]
                        .iter()
                        .map(|(ids, v)| (with_samplers(&ids.iter().map(|&i| words[i]).collect::<Vec<_>>()), *v))
                        .collect(),
                );
            }
            made.into_iter().map(Option::unwrap).collect()
        };
        let want: Vec<Vec<u8>> = made(0).iter().map(|p| bytes_of(p)).collect();
        // The registers are the translation's: s<n> at position n, per stage.
        assert!(want[2].len() >= 6 * 52);
        assert_ne!(want[0], want[1], "another order in the code is another root signature");
        for round in 1..=100u64 {
            let shaders = made(round);
            let order = shuffled(pipelines.len(), round * 31);
            let got: Vec<(usize, Vec<u8>)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..8)
                    .map(|t| {
                        let (order, shaders, bytes_of) = (&order, &shaders, &bytes_of);
                        s.spawn(move || {
                            order.iter().skip(t).step_by(8).map(|&p| (p, bytes_of(&shaders[p]))).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            assert_eq!(got.len(), pipelines.len());
            for (p, bytes) in got {
                assert_eq!(bytes, want[p], "round {round}, pipeline {p}");
            }
        }
        // And each stage's samplers are at s0.. in the code's order.
        let b = bindings(&[(&made(7)[2][1].0, ps)]).unwrap();
        let registers: Vec<u32> = b.samplers.iter().map(|s| s.ShaderRegister).collect();
        assert_eq!(registers, [0, 1, 2, 3]);
        let filters: Vec<i32> = b.samplers.iter().map(|s| s.Filter.0).collect();
        let decoded: Vec<i32> = [1, 4, 5, 0].map(|i| victory_shader::emit::StaticSampler::from_words(words[i]).filter as i32).to_vec();
        assert_eq!(filters, decoded);
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }

    /// Only a depth test without depth writes, stencil or bias can be
    /// repeated before a program's memory writes; the window glass's
    /// prepass (depth on, write 0, GREATER_EQUAL, stencil off) is one.
    #[test]
    fn only_plain_depth_tests_guard_memory_writes() {
        let mut prepass = GraphicsState::default();
        prepass.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        prepass.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        assert_eq!(prepass.guard_func(), Ok(7));
        let off = |change: fn(&mut GraphicsState)| {
            let mut g = GraphicsState::default();
            g.depth = prepass.depth;
            change(&mut g);
            g.guard_func()
        };
        // Each by the reason the draw's counter sorts it by.
        assert_eq!(off(|g| g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL), Err(GUARD_WRITES_DEPTH));
        assert_eq!(off(|g| g.depth.StencilEnable = true.into()), Err(GUARD_STENCIL));
        assert_eq!(off(|g| g.depth.DepthEnable = false.into()), Err(GUARD_TEST_OFF));
        assert_eq!(off(|g| g.rasterizer.DepthBias = 1), Err(GUARD_BIAS));
        assert_eq!(off(|g| g.rasterizer.SlopeScaledDepthBias = -0.5), Err(GUARD_BIAS));
        assert_eq!(off(|g| g.depth.DepthFunc = D3D12_COMPARISON_FUNC(0)), Err(GUARD_FUNC));
        // The default state writes depth.
        assert_eq!(GraphicsState::default().guard_func(), Err(GUARD_WRITES_DEPTH));
    }

    /// The bytes of a subobject of type `kind` with `value` at `at` (4, or
    /// 8 for one holding pointers), and `junk` in the byte ranges `pads`
    /// of `value` that its padding leaves.
    fn subobject<T: Copy>(
        kind: u32,
        at: usize,
        value: T,
        pads: &[std::ops::Range<usize>],
        junk: u8,
    ) -> Vec<u8> {
        let mut bytes = vec![junk; at + size_of::<T>()];
        bytes[..4].copy_from_slice(&kind.to_le_bytes());
        // SAFETY: there is room for a `T` at `at`.
        unsafe { bytes.as_mut_ptr().add(at).cast::<T>().write_unaligned(value) };
        for pad in pads {
            bytes[at + pad.start..at + pad.end].fill(junk);
        }
        bytes
    }

    /// The subobjects of each kind a stream holds, as the title builds
    /// them, with `junk` in their padding: one test state per kind, and
    /// one state of them all.
    fn test_states(junk: u8) -> Vec<Vec<Vec<u8>>> {
        use std::mem::offset_of;
        let mut blend = GraphicsState::default().blend;
        blend.AlphaToCoverageEnable = true.into();
        blend.IndependentBlendEnable = true.into();
        for (i, t) in blend.RenderTarget.iter_mut().enumerate() {
            t.BlendEnable = (i % 2 == 0).into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            t.BlendOpAlpha = D3D12_BLEND_OP_MAX;
            t.LogicOp = D3D12_LOGIC_OP_AND;
            t.RenderTargetWriteMask = i as u8;
        }
        let target = size_of::<D3D12_RENDER_TARGET_BLEND_DESC>();
        let blend_pads: Vec<_> = (0..8)
            .map(|i| {
                let at = offset_of!(D3D12_BLEND_DESC, RenderTarget) + i * target;
                let mask = offset_of!(D3D12_RENDER_TARGET_BLEND_DESC, RenderTargetWriteMask);
                at + mask + 1..at + target
            })
            .collect();
        let rasterizer = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_WIREFRAME,
            CullMode: D3D12_CULL_MODE_FRONT,
            FrontCounterClockwise: true.into(),
            DepthBias: -3,
            DepthBiasClamp: 0.25,
            SlopeScaledDepthBias: -1.5,
            DepthClipEnable: false.into(),
            MultisampleEnable: true.into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 4,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
        };
        let face = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_ZERO,
            StencilDepthFailOp: D3D12_STENCIL_OP_INCR,
            StencilPassOp: D3D12_STENCIL_OP_REPLACE,
            StencilFunc: D3D12_COMPARISON_FUNC_EQUAL,
        };
        let depth = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            StencilEnable: true.into(),
            StencilReadMask: 0x0f,
            StencilWriteMask: 0xf0,
            FrontFace: face,
            BackFace: D3D12_DEPTH_STENCILOP_DESC {
                StencilFunc: D3D12_COMPARISON_FUNC_NEVER,
                ..face
            },
        };
        let depth_pads = [offset_of!(D3D12_DEPTH_STENCIL_DESC, StencilWriteMask) + 1
            ..offset_of!(D3D12_DEPTH_STENCIL_DESC, FrontFace)];
        let depth1 = D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: depth.DepthEnable,
            DepthWriteMask: depth.DepthWriteMask,
            DepthFunc: depth.DepthFunc,
            StencilEnable: depth.StencilEnable,
            StencilReadMask: depth.StencilReadMask,
            StencilWriteMask: depth.StencilWriteMask,
            FrontFace: depth.FrontFace,
            BackFace: depth.BackFace,
            DepthBoundsTestEnable: true.into(),
        };
        let depth1_pads = [offset_of!(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1
            ..offset_of!(D3D12_DEPTH_STENCIL_DESC1, FrontFace)];
        // Two named elements; the title's names and elements live only
        // for the creation call (here: the test).
        static NAMES: [&CStr; 2] = [c"POSITION", c"TEXCOORD"];
        let elements = Box::leak(Box::new([
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(NAMES[0].as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT(118),
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(NAMES[1].as_ptr().cast()),
                SemanticIndex: 3,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 1,
            },
        ]));
        let layout = D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elements.as_ptr(),
            NumElements: 2,
        };
        let layout_size = size_of::<D3D12_INPUT_LAYOUT_DESC>();
        let layout_pads = [layout_size - 4..layout_size];
        let targets = D3D12_RT_FORMAT_ARRAY {
            RTFormats: [118, 119, 120, 28, 10, 2, 24, 16].map(DXGI_FORMAT),
            NumRenderTargets: 8,
        };
        let samples = DXGI_SAMPLE_DESC {
            Count: 4,
            Quality: 1,
        };
        let each = vec![
            subobject(8, 4, blend, &blend_pads, junk),
            subobject(9, 4, 0x00ff_00ffu32, &[], junk),
            subobject(10, 4, rasterizer, &[], junk),
            subobject(11, 4, depth, &depth_pads, junk),
            subobject(21, 4, depth1, &depth1_pads, junk),
            subobject(12, 8, layout, &layout_pads, junk),
            subobject(13, 4, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF.0, &[], junk),
            subobject(14, 4, RECTANGLES, &[], junk),
            subobject(15, 4, targets, &[], junk),
            subobject(16, 4, 119u32, &[], junk),
            subobject(17, 4, samples, &[], junk),
        ];
        let mut states: Vec<Vec<Vec<u8>>> = vec![Vec::new()];
        states.extend(each.iter().map(|s| vec![s.clone()]));
        states.push(each);
        states
    }

    /// The state the subobjects `subobjects` give.
    fn read_state(subobjects: &[Vec<u8>]) -> GraphicsState {
        let mut g = GraphicsState::default();
        for s in subobjects {
            let kind = u32::from_le_bytes(s[..4].try_into().unwrap());
            // SAFETY: a whole subobject of its kind.
            unsafe { g.read(kind, s.as_ptr()) };
        }
        g
    }

    /// Each state, read as from the title, decodes from its recipe bytes
    /// to the same state: the same description, the same title pipeline
    /// key and the same bytes again. The padding's junk is in no byte.
    #[test]
    fn states_read_back_from_their_recipes() {
        use super::super::make::Pending;
        let shaders = vec![
            super::super::shader("vertex", b"state round trip vs"),
            super::super::shader("pixel", b"state round trip ps"),
        ];
        let key = |g: GraphicsState| Pending::new(shaders.clone(), Some(Box::new(g))).key;
        let (clean, junk) = (test_states(0), test_states(0xa5));
        assert_eq!(clean.len(), 13);
        for (subobjects, junk) in clean.iter().zip(&junk) {
            let g = read_state(subobjects);
            let mut bytes = Vec::new();
            g.encode(&mut bytes);
            let mut other = Vec::new();
            read_state(junk).encode(&mut other);
            assert_eq!(bytes, other, "padding reached the recipe");
            let back = GraphicsState::decode(&bytes).expect("decodes");
            assert_eq!(back.describe(), g.describe());
            let mut again = Vec::new();
            back.encode(&mut again);
            assert_eq!(again, bytes);
            assert_eq!(
                (back.raw_inputs.as_slice(), back.raw_targets, back.raw_depth_format),
                (g.raw_inputs.as_slice(), g.raw_targets, g.raw_depth_format)
            );
            let described = g.describe();
            assert_eq!(key(back), key(g), "{described}");
            // Short or long, the bytes are not a state.
            for len in 0..bytes.len() {
                assert!(GraphicsState::decode(&bytes[..len]).is_none(), "cut at {len}");
            }
            bytes.push(0);
            assert!(GraphicsState::decode(&bytes).is_none());
        }
        // The formats are kept as the title gave them, and mapped again.
        let all = GraphicsState::decode(&{
            let mut bytes = Vec::new();
            read_state(clean.last().unwrap()).encode(&mut bytes);
            bytes
        })
        .unwrap();
        assert_eq!((all.raw_targets[0], all.targets.RTFormats[0].0), (118, 45));
        assert_eq!((all.raw_depth_format, all.depth_format.0), (119, 46));
        assert_eq!((all.raw_inputs[0], all.inputs[0].Format.0), (118, 45));
        // SAFETY: the decoded state's names are its own.
        assert_eq!(unsafe { CStr::from_ptr(all.inputs[1].SemanticName.0.cast()) }, c"TEXCOORD");
        assert_eq!(all.topology.0, RECTANGLES);
        assert!(all.depth_bounds && all.depth.StencilWriteMask == 0xf0);
        assert_eq!(all.blend.RenderTarget[7].RenderTargetWriteMask, 7);
        // Bytes no state has.
        assert!(GraphicsState::decode(b"not a graphics state").is_none());
        let mut default = Vec::new();
        GraphicsState::default().encode(&mut default);
        assert!(GraphicsState::decode(&vec![0xff; default.len()]).is_none());
        assert!(GraphicsState::decode(&[]).is_none());
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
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
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }
}
