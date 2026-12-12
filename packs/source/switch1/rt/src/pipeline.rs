//! The 3D engine's state as Vulkan: the Maxwell enums' host equivalents, and graphics pipelines
//! made from what a draw needs fixed ([`Key`]). Everything Vulkan 1.3 can set while recording
//! (viewport, scissor, culling, depth and stencil tests, topology within its class, primitive
//! restart, depth bias, blend constants) is dynamic and set per draw by [`crate::render`].
//!
//! Register numbers are the 3D engine's method numbers (byte offset / 4).

use crate::gpu::fatal;
use crate::render::HashMap;
use vulkan::Gpu;
use vulkan::ash::vk;

/// A Maxwell PrimitiveTopology (DrawBegin bits 0-15) as a host topology.
pub fn topology(t: u32) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    match t {
        0 => T::POINT_LIST,
        1 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 => T::TRIANGLE_FAN,
        7 => T::TRIANGLE_LIST, // quads: drawn as two triangles each (render.rs)
        0xa => T::LINE_LIST_WITH_ADJACENCY,
        0xb => T::LINE_STRIP_WITH_ADJACENCY,
        0xc => T::TRIANGLE_LIST_WITH_ADJACENCY,
        0xd => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        _ => fatal(format!("primitive topology {t:#x} is not implemented")),
    }
}

/// The class a topology belongs to: what a pipeline fixes when the topology itself is dynamic.
pub fn topology_class(t: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    match t {
        T::POINT_LIST => T::POINT_LIST,
        T::LINE_LIST | T::LINE_STRIP | T::LINE_LIST_WITH_ADJACENCY | T::LINE_STRIP_WITH_ADJACENCY => T::LINE_LIST,
        _ => T::TRIANGLE_LIST,
    }
}

/// A ComparisonOp, D3D (1-8) or GL (0x200-0x207) numbering.
pub fn compare(op: u32) -> vk::CompareOp {
    use vk::CompareOp as C;
    match op {
        1 | 0x200 => C::NEVER,
        2 | 0x201 => C::LESS,
        3 | 0x202 => C::EQUAL,
        4 | 0x203 => C::LESS_OR_EQUAL,
        5 | 0x204 => C::GREATER,
        6 | 0x205 => C::NOT_EQUAL,
        7 | 0x206 => C::GREATER_OR_EQUAL,
        8 | 0x207 => C::ALWAYS,
        _ => fatal(format!("comparison {op:#x} is not implemented")),
    }
}

pub fn stencil_op(op: u32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match op {
        1 | 0x1e00 => S::KEEP,
        2 | 0 => S::ZERO,
        3 | 0x1e01 => S::REPLACE,
        4 | 0x1e02 => S::INCREMENT_AND_CLAMP,
        5 | 0x1e03 => S::DECREMENT_AND_CLAMP,
        6 | 0x150a => S::INVERT,
        7 | 0x8507 => S::INCREMENT_AND_WRAP,
        8 | 0x8508 => S::DECREMENT_AND_WRAP,
        _ => fatal(format!("stencil operation {op:#x} is not implemented")),
    }
}

fn blend_op(e: u32) -> vk::BlendOp {
    use vk::BlendOp as B;
    match e {
        1 | 0x8006 => B::ADD,
        2 | 0x800a => B::SUBTRACT,
        3 | 0x800b => B::REVERSE_SUBTRACT,
        4 | 0x8007 => B::MIN,
        5 | 0x8008 => B::MAX,
        _ => fatal(format!("blend equation {e:#x} is not implemented")),
    }
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match f {
        0x1 | 0x4000 => F::ZERO,
        0x2 | 0x4001 => F::ONE,
        0x3 | 0x4300 => F::SRC_COLOR,
        0x4 | 0x4301 => F::ONE_MINUS_SRC_COLOR,
        0x5 | 0x4302 => F::SRC_ALPHA,
        0x6 | 0x4303 => F::ONE_MINUS_SRC_ALPHA,
        0x7 | 0x4304 => F::DST_ALPHA,
        0x8 | 0x4305 => F::ONE_MINUS_DST_ALPHA,
        0x9 | 0x4306 => F::DST_COLOR,
        0xa | 0x4307 => F::ONE_MINUS_DST_COLOR,
        0xb | 0x4308 => F::SRC_ALPHA_SATURATE,
        0xe | 0xc001 => F::CONSTANT_COLOR,
        0xf | 0xc002 => F::ONE_MINUS_CONSTANT_COLOR,
        0xc003 => F::CONSTANT_ALPHA,
        0xc004 => F::ONE_MINUS_CONSTANT_ALPHA,
        0x10 | 0xc900 => F::SRC1_COLOR,
        0x11 | 0xc901 => F::ONE_MINUS_SRC1_COLOR,
        0x12 | 0xc902 => F::SRC1_ALPHA,
        0x13 | 0xc903 => F::ONE_MINUS_SRC1_ALPHA,
        _ => fatal(format!("blend factor {f:#x} is not implemented")),
    }
}

pub fn cull_mode(enabled: u32, face: u32) -> vk::CullModeFlags {
    if enabled == 0 {
        return vk::CullModeFlags::NONE;
    }
    match face {
        0x404 => vk::CullModeFlags::FRONT,
        0x405 => vk::CullModeFlags::BACK,
        0x408 => vk::CullModeFlags::FRONT_AND_BACK,
        _ => fatal(format!("cull face {face:#x} is not implemented")),
    }
}

/// A FrontFace, turned over when WindowOrigin (0x4eb) flips y.
pub fn front_face(face: u32, origin: u32) -> vk::FrontFace {
    let cw = match face {
        0x900 => true,
        0x901 => false,
        _ => fatal(format!("front face {face:#x} is not implemented")),
    };
    if cw ^ (origin >> 4 & 1 != 0) { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE }
}

fn polygon_mode(m: u32) -> vk::PolygonMode {
    match m {
        0x1b00 => vk::PolygonMode::POINT,
        0x1b01 => vk::PolygonMode::LINE,
        0x1b02 | 0 => vk::PolygonMode::FILL,
        _ => fatal(format!("polygon mode {m:#x} is not implemented")),
    }
}

/// A vertex attribute's format (VertexAttribute bits 21-26 size, 27-29 type, 31 BGRA) and the
/// bytes it reads.
pub fn attribute_format(a: u32) -> (vk::Format, u32) {
    use vk::Format as F;
    let (size, ty, bgra) = (a >> 21 & 0x3f, a >> 27 & 7, a >> 31 != 0);
    // Per size: its bytes, then the format for SNORM, UNORM, SINT, UINT, USCALED, SSCALED, FLOAT.
    let row: (u32, [F; 7]) = match size {
        0x01 => (
            16,
            [
                F::UNDEFINED,
                F::UNDEFINED,
                F::R32G32B32A32_SINT,
                F::R32G32B32A32_UINT,
                F::UNDEFINED,
                F::UNDEFINED,
                F::R32G32B32A32_SFLOAT,
            ],
        ),
        0x02 => (
            12,
            [
                F::UNDEFINED,
                F::UNDEFINED,
                F::R32G32B32_SINT,
                F::R32G32B32_UINT,
                F::UNDEFINED,
                F::UNDEFINED,
                F::R32G32B32_SFLOAT,
            ],
        ),
        0x03 => (
            8,
            [
                F::R16G16B16A16_SNORM,
                F::R16G16B16A16_UNORM,
                F::R16G16B16A16_SINT,
                F::R16G16B16A16_UINT,
                F::R16G16B16A16_USCALED,
                F::R16G16B16A16_SSCALED,
                F::R16G16B16A16_SFLOAT,
            ],
        ),
        0x04 => (
            8,
            [F::UNDEFINED, F::UNDEFINED, F::R32G32_SINT, F::R32G32_UINT, F::UNDEFINED, F::UNDEFINED, F::R32G32_SFLOAT],
        ),
        0x05 => (
            6,
            [
                F::R16G16B16_SNORM,
                F::R16G16B16_UNORM,
                F::R16G16B16_SINT,
                F::R16G16B16_UINT,
                F::R16G16B16_USCALED,
                F::R16G16B16_SSCALED,
                F::R16G16B16_SFLOAT,
            ],
        ),
        0x0a | 0x33 => (
            4,
            [
                F::R8G8B8A8_SNORM,
                F::R8G8B8A8_UNORM,
                F::R8G8B8A8_SINT,
                F::R8G8B8A8_UINT,
                F::R8G8B8A8_USCALED,
                F::R8G8B8A8_SSCALED,
                F::UNDEFINED,
            ],
        ),
        0x0f => (
            4,
            [
                F::R16G16_SNORM,
                F::R16G16_UNORM,
                F::R16G16_SINT,
                F::R16G16_UINT,
                F::R16G16_USCALED,
                F::R16G16_SSCALED,
                F::R16G16_SFLOAT,
            ],
        ),
        0x12 => (4, [F::UNDEFINED, F::UNDEFINED, F::R32_SINT, F::R32_UINT, F::UNDEFINED, F::UNDEFINED, F::R32_SFLOAT]),
        0x13 => (
            3,
            [
                F::R8G8B8_SNORM,
                F::R8G8B8_UNORM,
                F::R8G8B8_SINT,
                F::R8G8B8_UINT,
                F::R8G8B8_USCALED,
                F::R8G8B8_SSCALED,
                F::UNDEFINED,
            ],
        ),
        0x18 => (
            2,
            [F::R8G8_SNORM, F::R8G8_UNORM, F::R8G8_SINT, F::R8G8_UINT, F::R8G8_USCALED, F::R8G8_SSCALED, F::UNDEFINED],
        ),
        0x1b => {
            (2, [F::R16_SNORM, F::R16_UNORM, F::R16_SINT, F::R16_UINT, F::R16_USCALED, F::R16_SSCALED, F::R16_SFLOAT])
        }
        0x1d => (1, [F::R8_SNORM, F::R8_UNORM, F::R8_SINT, F::R8_UINT, F::R8_USCALED, F::R8_SSCALED, F::UNDEFINED]),
        0x30 => (
            4,
            [
                F::A2B10G10R10_SNORM_PACK32,
                F::A2B10G10R10_UNORM_PACK32,
                F::A2B10G10R10_SINT_PACK32,
                F::A2B10G10R10_UINT_PACK32,
                F::A2B10G10R10_USCALED_PACK32,
                F::A2B10G10R10_SSCALED_PACK32,
                F::UNDEFINED,
            ],
        ),
        0x31 => (
            4,
            [
                F::UNDEFINED,
                F::UNDEFINED,
                F::UNDEFINED,
                F::UNDEFINED,
                F::UNDEFINED,
                F::UNDEFINED,
                F::B10G11R11_UFLOAT_PACK32,
            ],
        ),
        _ => (0, [F::UNDEFINED; 7]),
    };
    let mut f = if (1..=7).contains(&ty) { row.1[ty as usize - 1] } else { F::UNDEFINED };
    if bgra {
        f = match f {
            F::R8G8B8A8_UNORM => F::B8G8R8A8_UNORM,
            F::R8G8B8A8_SNORM => F::B8G8R8A8_SNORM,
            _ => F::UNDEFINED,
        };
    }
    if f == F::UNDEFINED {
        fatal(format!("vertex attribute format {a:#x} (size {size:#x}, type {ty}, bgra {bgra}) is not implemented"));
    }
    (f, row.0)
}

/// A render target's blending (BlendPerTarget at 0x780 + 8 i when BlendPerTargetEnabled (0x4b9)
/// is set, else the common Blend at 0x4cf; enabled per target at 0x4d8 + i) and color write mask
/// (0x680 + i, or 0x680 for all with ColorMaskCommon (0x3e4)).
pub fn blend_attachment(r: &[u32], i: usize) -> vk::PipelineColorBlendAttachmentState {
    let m = r[0x680 + if r[0x3e4] != 0 { 0 } else { i }];
    let mut mask = vk::ColorComponentFlags::empty();
    for (bit, c) in [
        (0, vk::ColorComponentFlags::R),
        (4, vk::ColorComponentFlags::G),
        (8, vk::ColorComponentFlags::B),
        (12, vk::ColorComponentFlags::A),
    ] {
        if m >> bit & 1 != 0 {
            mask |= c;
        }
    }
    let a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
    if r[0x4d8 + i] == 0 {
        return a;
    }
    // color op, source, destination, alpha op, source, destination
    let b = if r[0x4b9] != 0 {
        let p = &r[0x780 + i * 8..];
        [p[1], p[2], p[3], p[4], p[5], p[6]]
    } else {
        let p = &r[0x4cf..];
        [p[1], p[2], p[3], p[4], p[5], p[7]]
    };
    a.blend_enable(true)
        .color_blend_op(blend_op(b[0]))
        .src_color_blend_factor(blend_factor(b[1]))
        .dst_color_blend_factor(blend_factor(b[2]))
        .alpha_blend_op(blend_op(b[3]))
        .src_alpha_blend_factor(blend_factor(b[4]))
        .dst_alpha_blend_factor(blend_factor(b[5]))
}

/// A vertex attribute as a pipeline fixes it: location, binding, format, offset.
pub type Attribute = (u32, u32, vk::Format, u32);

/// What a pipeline fixes.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct Key {
    pub vertex: vk::ShaderModule,
    pub fragment: Option<vk::ShaderModule>,
    /// Bindings: per vertex (false) or per instance (true).
    pub bindings: Vec<bool>,
    pub attributes: Vec<Attribute>,
    pub class: vk::PrimitiveTopology,
    pub polygon: u32,
    pub colors: Vec<vk::Format>,
    /// Blend states, as raw words (the Vulkan struct has no Hash).
    pub blends: Vec<[u32; 8]>,
    pub depth: vk::Format,
    pub stencil: vk::Format,
    /// Depth clamp instead of clipping at the near and far planes.
    pub depth_clamp: bool,
}

fn pack(b: &vk::PipelineColorBlendAttachmentState) -> [u32; 8] {
    [
        b.blend_enable,
        b.src_color_blend_factor.as_raw() as u32,
        b.dst_color_blend_factor.as_raw() as u32,
        b.color_blend_op.as_raw() as u32,
        b.src_alpha_blend_factor.as_raw() as u32,
        b.dst_alpha_blend_factor.as_raw() as u32,
        b.alpha_blend_op.as_raw() as u32,
        b.color_write_mask.as_raw(),
    ]
}

fn unpack(p: &[u32; 8]) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: p[0],
        src_color_blend_factor: vk::BlendFactor::from_raw(p[1] as i32),
        dst_color_blend_factor: vk::BlendFactor::from_raw(p[2] as i32),
        color_blend_op: vk::BlendOp::from_raw(p[3] as i32),
        src_alpha_blend_factor: vk::BlendFactor::from_raw(p[4] as i32),
        dst_alpha_blend_factor: vk::BlendFactor::from_raw(p[5] as i32),
        alpha_blend_op: vk::BlendOp::from_raw(p[6] as i32),
        color_write_mask: vk::ColorComponentFlags::from_raw(p[7]),
    }
}

impl Key {
    pub fn set_blends(&mut self, b: &[vk::PipelineColorBlendAttachmentState]) {
        self.blends.clear();
        self.blends.extend(b.iter().map(pack));
    }

    /// The polygon mode (PolygonModeFront, 0x36b; the back face must match).
    pub fn polygon_mode(r: &[u32]) -> u32 {
        if r[0x36b] != r[0x36c] && r[0x36c] != 0 {
            fatal(format!(
                "different front and back polygon modes ({:#x}, {:#x}) are not implemented",
                r[0x36b], r[0x36c]
            ));
        }
        polygon_mode(r[0x36b]).as_raw() as u32
    }

    /// Whether depth is clamped rather than clipped: ViewportClipControl (0x64f) bits 11-13, the
    /// geometry clip, other than Passthrough (1), FrustumXYZ (3) and FrustumZ (5) leaves z
    /// unclipped and the pixel's depth clamped to the viewport's range (Eden's
    /// `UpdateDepthClampEnable`; THIRD_PARTY.md). Shadow maps rely on it: a caster nearer the
    /// light than the near plane still lands in the map, at its nearest depth.
    pub fn depth_clamp(r: &[u32]) -> bool {
        !matches!(r[0x64f] >> 11 & 7, 1 | 3 | 5)
    }
}

/// The dynamic state every pipeline has.
const DYNAMIC: &[vk::DynamicState] = &[
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::LINE_WIDTH,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
];

pub use switch1_gpu::shader::{STORAGE, TEXTURES};

/// The descriptor set layout every stage uses (constant buffers as storage buffers at 0-17, then
/// textures, then storage buffers for global memory), the pipeline layout of a vertex (set 0) and a fragment (set 1) stage, and the
/// pipelines made.
pub struct Pipelines {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    cache: HashMap<Key, vk::Pipeline>,
    compute: HashMap<vk::ShaderModule, vk::Pipeline>,
}

impl Pipelines {
    pub fn new(gpu: &Gpu) -> Pipelines {
        let d = &gpu.device;
        let stages = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
        let mut bindings = vec![];
        for b in 0..switch1_gpu::shader::CBUFS {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
            );
        }
        for t in 0..TEXTURES {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(switch1_gpu::shader::CBUFS + t)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(stages),
            );
        }
        for j in 0..STORAGE {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(switch1_gpu::shader::CBUFS + TEXTURES + j)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages),
            );
        }
        // SAFETY: valid device and create infos.
        unsafe {
            let set_layout = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap_or_else(|e| fatal(format!("vkCreateDescriptorSetLayout: {e}")));
            let sets = [set_layout, set_layout];
            let layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None)
                .unwrap_or_else(|e| fatal(format!("vkCreatePipelineLayout: {e}")));
            Pipelines { set_layout, layout, cache: HashMap::default(), compute: HashMap::default() }
        }
    }

    pub fn get(&mut self, gpu: &Gpu, key: &Key) -> vk::Pipeline {
        if let Some(&p) = self.cache.get(key) {
            return p;
        }
        for &(_, _, f, _) in &key.attributes {
            // SAFETY: valid physical device.
            let have = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, f) };
            if !have.buffer_features.contains(vk::FormatFeatureFlags::VERTEX_BUFFER) {
                fatal(format!("{} cannot read vertex attributes of format {f:?}", gpu.name));
            }
        }
        let stage = |s, m| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main");
        let mut stages = vec![stage(vk::ShaderStageFlags::VERTEX, key.vertex)];
        if let Some(f) = key.fragment {
            stages.push(stage(vk::ShaderStageFlags::FRAGMENT, f));
        }
        let bindings: Vec<_> = key
            .bindings
            .iter()
            .enumerate()
            .map(|(i, &instanced)| {
                vk::VertexInputBindingDescription::default().binding(i as u32).stride(0).input_rate(if instanced {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                })
            })
            .collect();
        let attributes: Vec<_> = key
            .attributes
            .iter()
            .map(|&(location, binding, format, offset)| {
                vk::VertexInputAttributeDescription::default()
                    .location(location)
                    .binding(binding)
                    .format(format)
                    .offset(offset)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(key.class);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(key.depth_clamp)
            .polygon_mode(vk::PolygonMode::from_raw(key.polygon as i32))
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let blends: Vec<_> = key.blends.iter().map(unpack).collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(DYNAMIC);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&key.colors)
            .depth_attachment_format(key.depth)
            .stencil_attachment_format(key.stencil);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering);
        // SAFETY: valid device and create info; the shader modules live as long as the cache.
        let p = unsafe { gpu.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
            .unwrap_or_else(|(_, e)| fatal(format!("vkCreateGraphicsPipelines: {e}")))[0];
        self.cache.insert(key.clone(), p);
        p
    }

    /// The pipeline running compute program `module`.
    pub fn compute(&mut self, gpu: &Gpu, module: vk::ShaderModule) -> vk::Pipeline {
        if let Some(&p) = self.compute.get(&module) {
            return p;
        }
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout);
        // SAFETY: valid device and create info; the module lives as long as the cache.
        let p = unsafe { gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
            .unwrap_or_else(|(_, e)| fatal(format!("vkCreateComputePipelines: {e}")))[0];
        self.compute.insert(module, p);
        p
    }

    /// Destroys the pipelines and layouts, once the device is done with them.
    pub fn destroy(&mut self, gpu: &Gpu) {
        // SAFETY: nothing uses them any more.
        unsafe {
            for (_, p) in self.cache.drain() {
                gpu.device.destroy_pipeline(p, None);
            }
            for (_, p) in self.compute.drain() {
                gpu.device.destroy_pipeline(p, None);
            }
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Topologies whose primitives a restart index can end.
pub fn restartable(t: vk::PrimitiveTopology) -> bool {
    use vk::PrimitiveTopology as T;
    matches!(
        t,
        T::LINE_STRIP
            | T::TRIANGLE_STRIP
            | T::TRIANGLE_FAN
            | T::LINE_STRIP_WITH_ADJACENCY
            | T::TRIANGLE_STRIP_WITH_ADJACENCY
    )
}
