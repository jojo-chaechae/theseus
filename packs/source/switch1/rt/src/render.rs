//! The GPU's rendering on the host's, through Vulkan. The command processor ([`crate::gpu`])
//! decodes the 3D engine's registers into [`Surface`]s and operations; this module does them.
//!
//! A surface the GPU renders to lives in a host image ([`Target`]), found by its guest memory's
//! host address. A new target starts with what guest memory holds; after the GPU writes it, guest
//! memory is out of date until something reads it through [`Renderer::flush`] (vi, to show a
//! frame). Writes to guest memory by the CPU or by copies after a target is made are not seen by
//! it, and depth buffers never go back to guest memory (docs/dev/debt.md).
//!
//! A draw ([`Draw`]) runs the translated vertex and pixel programs ([`switch1_gpu::shader`]) in a
//! pipeline made from the 3D state ([`crate::pipeline`]). What it reads from guest memory, its
//! constant buffers, vertices and indices, is copied into a stream buffer when it is recorded; a
//! copy is reused until the submission ends or the GPU writes over its source. Draws that sample
//! textures are skipped (docs/dev/debt.md).
//!
//! Work is recorded into a command buffer and submitted at the end of each submission, or when a
//! flush needs it done. Every target stays in the GENERAL layout. Draws to the same attachments
//! share one dynamic rendering; everything else is fenced off from the operation before by a full
//! memory barrier.

use crate::gpu::fatal;
use crate::pipeline::{self, Key, Pipelines};
use std::collections::HashMap;
use std::sync::Arc;
use switch1_gpu::shader::{self, AttribType, Options, Shader, Stage};
use switch1_gpu::surface;
use vulkan::ash::vk;
use vulkan::{Buffer, Gpu, Image};

/// How a surface's bytes are laid out in guest memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    /// Rows of this many bytes.
    Pitch(u32),
    /// Block linear with blocks of `1 << n` GOBs.
    Block(u32),
}

/// A render target or depth buffer as the 3D engine's registers describe it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Surface {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    /// A RenderTargetFormat, or a DepthFormat for depth.
    pub format: u32,
    pub depth: bool,
    pub layout: Layout,
}

/// What kind of values a color format holds (how clear values are given).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Float,
    Uint,
    Sint,
}

/// A RenderTargetFormat's host format, bytes per pixel and kind.
pub fn color_format(f: u32) -> Option<(vk::Format, u32, Kind)> {
    use Kind::*;
    use vk::Format as F;
    Some(match f {
        0xc0 | 0xc3 => (F::R32G32B32A32_SFLOAT, 16, Float),
        0xc1 | 0xc4 => (F::R32G32B32A32_SINT, 16, Sint),
        0xc2 | 0xc5 => (F::R32G32B32A32_UINT, 16, Uint),
        0xc6 => (F::R16G16B16A16_UNORM, 8, Float),
        0xc7 => (F::R16G16B16A16_SNORM, 8, Float),
        0xc8 => (F::R16G16B16A16_SINT, 8, Sint),
        0xc9 => (F::R16G16B16A16_UINT, 8, Uint),
        0xca | 0xce => (F::R16G16B16A16_SFLOAT, 8, Float),
        0xcb => (F::R32G32_SFLOAT, 8, Float),
        0xcc => (F::R32G32_SINT, 8, Sint),
        0xcd => (F::R32G32_UINT, 8, Uint),
        0xcf | 0xe6 => (F::B8G8R8A8_UNORM, 4, Float),
        0xd0 | 0xe7 => (F::B8G8R8A8_SRGB, 4, Float),
        0xd1 => (F::A2B10G10R10_UNORM_PACK32, 4, Float),
        0xd2 => (F::A2B10G10R10_UINT_PACK32, 4, Uint),
        0xd5 | 0xf9 => (F::R8G8B8A8_UNORM, 4, Float),
        0xd6 | 0xfa => (F::R8G8B8A8_SRGB, 4, Float),
        0xd7 => (F::R8G8B8A8_SNORM, 4, Float),
        0xd8 => (F::R8G8B8A8_SINT, 4, Sint),
        0xd9 => (F::R8G8B8A8_UINT, 4, Uint),
        0xda => (F::R16G16_UNORM, 4, Float),
        0xdb => (F::R16G16_SNORM, 4, Float),
        0xdc => (F::R16G16_SINT, 4, Sint),
        0xdd => (F::R16G16_UINT, 4, Uint),
        0xde => (F::R16G16_SFLOAT, 4, Float),
        0xdf => (F::A2R10G10B10_UNORM_PACK32, 4, Float),
        0xe0 => (F::B10G11R11_UFLOAT_PACK32, 4, Float),
        0xe3 => (F::R32_SINT, 4, Sint),
        0xe4 => (F::R32_UINT, 4, Uint),
        0xe5 => (F::R32_SFLOAT, 4, Float),
        0xe8 => (F::R5G6B5_UNORM_PACK16, 2, Float),
        0xea => (F::R8G8_UNORM, 2, Float),
        0xeb => (F::R8G8_SNORM, 2, Float),
        0xec => (F::R8G8_SINT, 2, Sint),
        0xed => (F::R8G8_UINT, 2, Uint),
        0xee => (F::R16_UNORM, 2, Float),
        0xef => (F::R16_SNORM, 2, Float),
        0xf0 => (F::R16_SINT, 2, Sint),
        0xf1 => (F::R16_UINT, 2, Uint),
        0xf2 => (F::R16_SFLOAT, 2, Float),
        0xf3 => (F::R8_UNORM, 1, Float),
        0xf4 => (F::R8_SNORM, 1, Float),
        0xf5 => (F::R8_SINT, 1, Sint),
        0xf6 => (F::R8_UINT, 1, Uint),
        _ => return None,
    })
}

/// A DepthFormat's host formats (the first the device can render to is used), bytes per pixel
/// and aspects.
fn depth_format(f: u32) -> Option<(&'static [vk::Format], u32, vk::ImageAspectFlags)> {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    const D24S8: &[F] = &[F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT];
    Some(match f {
        0x0a => (&[F::D32_SFLOAT], 4, A::DEPTH),
        0x13 => (&[F::D16_UNORM], 2, A::DEPTH),
        0x14 | 0x16 => (D24S8, 4, A::DEPTH | A::STENCIL),
        0x15 => (&[F::X8_D24_UNORM_PACK32, F::D32_SFLOAT], 4, A::DEPTH),
        0x17 => (&[F::S8_UINT, F::D32_SFLOAT_S8_UINT], 1, A::STENCIL),
        0x19 => (&[F::D32_SFLOAT_S8_UINT], 8, A::DEPTH | A::STENCIL),
        _ => return None,
    })
}

impl Surface {
    /// Bytes per pixel.
    fn bpp(&self) -> u32 {
        let b =
            if self.depth { depth_format(self.format).map(|f| f.1) } else { color_format(self.format).map(|f| f.1) };
        b.unwrap_or_else(|| {
            fatal(format!(
                "{} format {:#x} is not implemented",
                if self.depth { "depth" } else { "color" },
                self.format
            ))
        })
    }

    /// The guest memory the surface covers.
    fn size(&self) -> usize {
        let (row, h) = (self.width as usize * self.bpp() as usize, self.height as usize);
        match self.layout {
            Layout::Pitch(p) => p as usize * (h - 1) + row,
            Layout::Block(bh) => surface::block_linear_size(row, h, bh),
        }
    }

    /// Copies rows of pixels out of guest memory `mem`.
    fn read(&self, mem: &[u8], rows: &mut [u8]) {
        let row = self.width as usize * self.bpp() as usize;
        match self.layout {
            Layout::Pitch(p) => {
                for (y, r) in rows.chunks_mut(row).enumerate() {
                    r.copy_from_slice(&mem[y * p as usize..][..row]);
                }
            }
            Layout::Block(bh) => surface::deswizzle(mem, row, self.height as usize, bh, rows),
        }
    }

    /// Copies rows of pixels into guest memory `mem`.
    fn write(&self, rows: &[u8], mem: &mut [u8]) {
        let row = self.width as usize * self.bpp() as usize;
        match self.layout {
            Layout::Pitch(p) => {
                for (y, r) in rows.chunks(row).enumerate() {
                    mem[y * p as usize..][..row].copy_from_slice(r);
                }
            }
            Layout::Block(bh) => surface::swizzle(rows, row, self.height as usize, bh, mem),
        }
    }
}

/// A surface the GPU renders to and its host image.
struct Target {
    surface: Surface,
    /// The host address of its guest memory, and the memory's size.
    host: usize,
    size: usize,
    image: Image,
    /// The image holds what the GPU wrote and guest memory does not have yet.
    newer: bool,
}

/// A command buffer, its fence, and what it uses that has to live until it is done: buffers and
/// images, stream buffers (filled up to `cursor`, chunk and offset) and descriptor pools (the
/// one sets come from next).
struct Slot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    keep: Vec<Buffer>,
    images: Vec<Image>,
    streams: Vec<Buffer>,
    cursor: (usize, u64),
    pools: Vec<vk::DescriptorPool>,
    pool: usize,
}

/// A stream buffer's size; what is larger gets a buffer of its own.
const CHUNK: u64 = 16 << 20;
/// Alignment of what goes into a stream buffer (the most a device may ask for storage buffers).
const ALIGN: u64 = 256;
/// Descriptor sets per pool.
const SETS: u32 = 256;

/// A translated program and what it was made from.
struct Compiled {
    opts: Options,
    code: Vec<u8>,
    module: vk::ShaderModule,
    shader: Shader,
}

/// The attachments of an open dynamic rendering: color views, depth view, render area.
#[derive(PartialEq)]
struct Pass {
    colors: Vec<vk::ImageView>,
    depth: Option<(vk::ImageView, vk::ImageAspectFlags)>,
    area: (u32, u32),
}

/// A draw as the 3D engine's registers describe it.
pub struct Draw<'a> {
    /// The 3D engine's registers.
    pub regs: &'a [u32],
    /// The color attachments, by fragment output.
    pub colors: Vec<Option<Surface>>,
    pub depth: Option<Surface>,
    /// The programs' addresses.
    pub vertex: u64,
    pub fragment: Option<u64>,
    /// The vertex and the fragment stage's constant buffers: address and size by slot.
    pub cbufs: [[(u64, u32); shader::CBUFS as usize]; 2],
    pub indexed: bool,
    pub instances: u32,
    pub trace: bool,
}

pub struct Renderer {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    current: usize,
    recording: bool,
    targets: HashMap<usize, Target>,
    pipelines: Pipelines,
    shaders: Vec<Compiled>,
    /// Programs by address.
    programs: HashMap<u64, Vec<usize>>,
    /// Guest memory copied into the stream this submission, by host address and size.
    uploads: HashMap<(usize, usize), (vk::Buffer, u64)>,
    pass: Option<Pass>,
    /// Zeros, for attributes that read no vertex buffer.
    zero: Buffer,
}

// Used with its lock held, by one thread at a time.
unsafe impl Send for Renderer {}

fn check<T>(r: Result<T, vk::Result>, what: &str) -> T {
    r.unwrap_or_else(|e| fatal(format!("{what}: {e}")))
}

/// A clear of one color target: its values as given (floats' bits, or integers) and the
/// rectangle, x, y, width, height.
pub struct ColorClear {
    pub target: Surface,
    pub values: [u32; 4],
    pub rect: [u32; 4],
}

pub struct DepthClear {
    pub target: Surface,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
    pub rect: [u32; 4],
}

impl Renderer {
    pub fn new(gpu: Arc<Gpu>) -> Renderer {
        let d = &gpu.device;
        // SAFETY: valid device and create infos.
        let (pool, slots) = unsafe {
            let pool = check(
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                ),
                "vkCreateCommandPool",
            );
            let cmds = check(
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(3),
                ),
                "vkAllocateCommandBuffers",
            );
            let slots = cmds
                .into_iter()
                .map(|cmd| Slot {
                    cmd,
                    fence: check(
                        d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None),
                        "vkCreateFence",
                    ),
                    keep: vec![],
                    images: vec![],
                    streams: vec![],
                    cursor: (0, 0),
                    pools: vec![],
                    pool: 0,
                })
                .collect();
            (pool, slots)
        };
        let mut zero = Buffer::new(&gpu, 64, vk::BufferUsageFlags::VERTEX_BUFFER).unwrap_or_else(|e| fatal(e));
        zero.bytes().fill(0);
        Renderer {
            pipelines: Pipelines::new(&gpu),
            gpu,
            pool,
            slots,
            current: 0,
            recording: false,
            targets: HashMap::new(),
            shaders: vec![],
            programs: HashMap::new(),
            uploads: HashMap::new(),
            pass: None,
            zero,
        }
    }

    /// The command buffer being recorded, begun if it was not, outside dynamic rendering.
    fn cmd(&mut self) -> vk::CommandBuffer {
        self.end_pass();
        self.begin()
    }

    /// Ends the open dynamic rendering, if there is one.
    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            // SAFETY: recording, inside the rendering begun by `draw`.
            unsafe { self.gpu.device.cmd_end_rendering(self.slots[self.current].cmd) };
        }
    }

    /// The command buffer being recorded, begun if it was not.
    fn begin(&mut self) -> vk::CommandBuffer {
        let d = &self.gpu.device;
        let s = &mut self.slots[self.current];
        if !self.recording {
            // SAFETY: the slot's last submission is waited for before its buffer is reused.
            unsafe {
                check(d.wait_for_fences(&[s.fence], true, u64::MAX), "vkWaitForFences");
                s.keep.clear();
                s.images.clear();
                s.cursor = (0, 0);
                for &p in &s.pools {
                    check(d.reset_descriptor_pool(p, vk::DescriptorPoolResetFlags::empty()), "vkResetDescriptorPool");
                }
                s.pool = 0;
                check(d.reset_fences(&[s.fence]), "vkResetFences");
                check(
                    d.begin_command_buffer(
                        s.cmd,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    ),
                    "vkBeginCommandBuffer",
                );
            }
            self.recording = true;
        }
        s.cmd
    }

    /// Orders everything recorded before against everything after.
    fn barrier(&mut self) {
        let c = self.cmd();
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let b = vk::MemoryBarrier::default().src_access_mask(all).dst_access_mask(all);
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        // SAFETY: recording.
        unsafe { self.gpu.device.cmd_pipeline_barrier(c, stage, stage, vk::DependencyFlags::empty(), &[b], &[], &[]) };
    }

    /// Submits what was recorded.
    pub fn submit(&mut self) {
        self.uploads.clear();
        if !self.recording {
            return;
        }
        self.end_pass();
        let s = &self.slots[self.current];
        // SAFETY: the buffer is recording; the fence was reset when it began.
        unsafe { check(self.gpu.device.end_command_buffer(s.cmd), "vkEndCommandBuffer") };
        let cmds = [s.cmd];
        self.gpu.submit(&[vk::SubmitInfo::default().command_buffers(&cmds)], s.fence).unwrap_or_else(|e| fatal(e));
        self.recording = false;
        self.current = (self.current + 1) % self.slots.len();
    }

    /// Submits what was recorded and waits for all of it.
    fn finish(&mut self) {
        self.submit();
        let fences: Vec<_> = self.slots.iter().map(|s| s.fence).collect();
        // SAFETY: valid fences.
        unsafe { check(self.gpu.device.wait_for_fences(&fences, true, u64::MAX), "vkWaitForFences") };
    }

    /// The host memory of `size` bytes at `host`.
    fn mem(host: usize, size: usize) -> &'static mut [u8] {
        // SAFETY: guest memory, mapped for the program's life; the GPU's view of it (`translate`).
        unsafe { std::slice::from_raw_parts_mut(host as *mut u8, size) }
    }

    /// The target for `s`, made (from guest memory) if there is none. Targets it overlaps in any
    /// other way are written back and dropped first.
    fn target(&mut self, s: Surface) -> &mut Target {
        let size = s.size();
        let host = crate::gpu::translate(s.va, size as u64) as usize;
        if self.targets.get(&host).is_some_and(|t| t.surface == s) {
            return self.targets.get_mut(&host).unwrap();
        }
        let stale: Vec<usize> =
            self.targets.values().filter(|t| t.host < host + size && host < t.host + t.size).map(|t| t.host).collect();
        if !stale.is_empty() {
            self.flush(host, size);
            self.cmd();
            for h in stale {
                // Recorded work may still use the image.
                let t = self.targets.remove(&h).unwrap();
                self.slots[self.current].images.push(t.image);
            }
        }
        let g = self.gpu.clone();
        let usage =
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let image = if s.depth {
            let (formats, _, aspect) = depth_format(s.format).unwrap();
            let want = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            let Some(&f) = formats.iter().find(|&&f| g.format_features(f).contains(want)) else {
                fatal(format!("{} cannot render depth format {:#x}", g.name, s.format))
            };
            Image::new(&g, f, aspect, s.width, s.height, usage | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        } else {
            let (f, _, _) = color_format(s.format).unwrap();
            if !g.format_features(f).contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                fatal(format!("{} cannot render color format {:#x} ({f:?})", g.name, s.format));
            }
            Image::new(
                &g,
                f,
                vk::ImageAspectFlags::COLOR,
                s.width,
                s.height,
                usage | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )
        }
        .unwrap_or_else(|e| fatal(e));
        let range = image.range();
        let (img, aspect) = (image.image, image.aspect);

        // Into GENERAL, with what guest memory holds. Depth starts undefined: its guest layout
        // differs from the host's (S8Z24 against D24S8), and games clear it before use.
        let c = self.cmd();
        let to_general = vk::ImageMemoryBarrier::default()
            .image(img)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        let d = &self.gpu.device;
        // SAFETY: recording; the image is new.
        unsafe {
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            )
        };
        if !s.depth {
            let rows = s.width as usize * s.bpp() as usize * s.height as usize;
            let mut staging =
                Buffer::new(&g, rows as u64, vk::BufferUsageFlags::TRANSFER_SRC).unwrap_or_else(|e| fatal(e));
            s.read(Self::mem(host, size), staging.bytes());
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: 1 });
            // SAFETY: recording; the staging buffer lives until the slot is done.
            unsafe { d.cmd_copy_buffer_to_image(c, staging.buffer, img, vk::ImageLayout::GENERAL, &[region]) };
            self.slots[self.current].keep.push(staging);
        }
        self.targets.insert(host, Target { surface: s, host, size, image, newer: false });
        self.targets.get_mut(&host).unwrap()
    }

    /// Writes what the GPU rendered to color surfaces overlapping `size` bytes of host memory at
    /// `host` back to guest memory. Depth buffers stay on the host (docs/dev/debt.md).
    pub fn flush(&mut self, host: usize, size: usize) {
        let hit: Vec<usize> = self
            .targets
            .values()
            .filter(|t| t.newer && !t.surface.depth && t.host < host + size && host < t.host + t.size)
            .map(|t| t.host)
            .collect();
        if hit.is_empty() {
            return;
        }
        let mut back = vec![];
        for h in hit {
            let t = &self.targets[&h];
            let s = t.surface;
            let rows = s.width as u64 * s.bpp() as u64 * s.height as u64;
            let buf = Buffer::new(&self.gpu, rows, vk::BufferUsageFlags::TRANSFER_DST).unwrap_or_else(|e| fatal(e));
            let (img, aspect) = (t.image.image, t.image.aspect);
            self.barrier();
            let c = self.cmd();
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: 1 });
            // SAFETY: recording; the buffer is read once the work is done.
            unsafe {
                self.gpu.device.cmd_copy_image_to_buffer(c, img, vk::ImageLayout::GENERAL, buf.buffer, &[region])
            };
            back.push((h, buf));
        }
        self.barrier();
        self.finish();
        for (h, mut buf) in back {
            let t = self.targets.get_mut(&h).unwrap();
            t.surface.write(buf.bytes(), Self::mem(t.host, t.size));
            t.newer = false;
        }
    }

    /// Runs `f` inside dynamic rendering to `image` (a color or depth attachment) over `rect`.
    fn render_to(
        &mut self,
        image: (vk::ImageView, vk::ImageAspectFlags),
        rect: vk::Rect2D,
        f: impl FnOnce(vk::CommandBuffer),
    ) {
        self.barrier();
        let c = self.cmd();
        let att = vk::RenderingAttachmentInfo::default()
            .image_view(image.0)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colors = [att];
        let mut info = vk::RenderingInfo::default().render_area(rect).layer_count(1);
        if image.1.contains(vk::ImageAspectFlags::COLOR) {
            info = info.color_attachments(&colors);
        } else {
            if image.1.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&att);
            }
            if image.1.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&att);
            }
        }
        let d = &self.gpu.device;
        // SAFETY: recording, with a valid attachment in GENERAL.
        unsafe {
            d.cmd_begin_rendering(c, &info);
            f(c);
            d.cmd_end_rendering(c);
        }
    }

    /// `rect` clamped to a `w` x `h` image, or None if nothing is left.
    fn clamp(rect: [u32; 4], w: u32, h: u32) -> Option<vk::Rect2D> {
        let (x, y) = (rect[0].min(w), rect[1].min(h));
        let (cw, ch) = (rect[2].min(w - x), rect[3].min(h - y));
        (cw > 0 && ch > 0).then_some(vk::Rect2D {
            offset: vk::Offset2D { x: x as i32, y: y as i32 },
            extent: vk::Extent2D { width: cw, height: ch },
        })
    }

    pub fn clear_color(&mut self, c: ColorClear) {
        let (_, _, kind) = color_format(c.target.format)
            .unwrap_or_else(|| fatal(format!("color format {:#x} is not implemented", c.target.format)));
        let t = self.target(c.target);
        t.newer = true;
        let (view, aspect, w, h) = (t.image.view, t.image.aspect, t.image.width, t.image.height);
        let Some(rect) = Self::clamp(c.rect, w, h) else { return };
        let v = c.values;
        let color = match kind {
            Kind::Float => vk::ClearColorValue { float32: v.map(f32::from_bits) },
            Kind::Uint => vk::ClearColorValue { uint32: v.map(|x| f32::from_bits(x) as u32) },
            Kind::Sint => vk::ClearColorValue { int32: v.map(|x| f32::from_bits(x) as i32) },
        };
        let att = [vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color },
        }];
        let rects = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
        let d = self.gpu.device.clone();
        // SAFETY: inside rendering to the target.
        self.render_to((view, aspect), rect, |cmd| unsafe { d.cmd_clear_attachments(cmd, &att, &rects) });
    }

    pub fn clear_depth(&mut self, c: DepthClear) {
        let t = self.target(c.target);
        t.newer = true;
        let (view, aspect, w, h) = (t.image.view, t.image.aspect, t.image.width, t.image.height);
        let Some(rect) = Self::clamp(c.rect, w, h) else { return };
        let mut mask = vk::ImageAspectFlags::empty();
        if c.depth.is_some() && aspect.contains(vk::ImageAspectFlags::DEPTH) {
            mask |= vk::ImageAspectFlags::DEPTH;
        }
        if c.stencil.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
            mask |= vk::ImageAspectFlags::STENCIL;
        }
        if mask.is_empty() {
            return;
        }
        let value = vk::ClearDepthStencilValue { depth: c.depth.unwrap_or(0.0), stencil: c.stencil.unwrap_or(0) };
        let att = [vk::ClearAttachment {
            aspect_mask: mask,
            color_attachment: 0,
            clear_value: vk::ClearValue { depth_stencil: value },
        }];
        let rects = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
        let d = self.gpu.device.clone();
        // SAFETY: inside rendering to the target.
        self.render_to((view, aspect), rect, |cmd| unsafe { d.cmd_clear_attachments(cmd, &att, &rects) });
    }

    /// `len` bytes of the slot's stream buffers: the buffer, the offset, and the bytes to fill.
    fn stream(&mut self, len: u64) -> (vk::Buffer, u64, &'static mut [u8]) {
        self.begin();
        let len = len.max(4);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER;
        let g = self.gpu.clone();
        let s = &mut self.slots[self.current];
        let buf = if len > CHUNK {
            s.keep.push(Buffer::new(&g, len, usage).unwrap_or_else(|e| fatal(e)));
            (s.keep.len() - 1, 0)
        } else {
            loop {
                if s.cursor.0 == s.streams.len() {
                    s.streams.push(Buffer::new(&g, CHUNK, usage).unwrap_or_else(|e| fatal(e)));
                }
                let off = s.cursor.1.next_multiple_of(ALIGN);
                if off + len <= CHUNK {
                    s.cursor.1 = off + len;
                    break (usize::MAX - s.cursor.0, off);
                }
                s.cursor = (s.cursor.0 + 1, 0);
            }
        };
        let b = if buf.0 > usize::MAX / 2 { &mut s.streams[usize::MAX - buf.0] } else { &mut s.keep[buf.0] };
        let (handle, ptr) = (b.buffer, b.bytes()[buf.1 as usize..].as_mut_ptr());
        // SAFETY: mapped memory of the slot's, which lives until the slot is reused; each range
        // is handed out once.
        (handle, buf.1, unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) })
    }

    /// `len` bytes of guest memory at host address `host`, in the stream.
    fn guest(&mut self, host: usize, len: usize) -> (vk::Buffer, u64) {
        if let Some(&b) = self.uploads.get(&(host, len)) {
            return b;
        }
        let (buf, off, dst) = self.stream(len as u64);
        dst[..len].copy_from_slice(Self::mem(host, len));
        self.uploads.insert((host, len), (buf, off));
        (buf, off)
    }

    /// The GPU wrote `len` bytes of guest memory at host address `host`: copies of it are stale.
    pub fn written(&mut self, host: usize, len: usize) {
        self.uploads.retain(|&(h, l), _| h >= host + len || host >= h + l);
    }

    /// The program at `va`, translated for `stage` with `opts` if it was not.
    fn shader(&mut self, stage: Stage, va: u64, opts: &Options) -> usize {
        let code = crate::gpu::read_program(va);
        let known = self.programs.entry(va).or_default();
        if let Some(&i) = known.iter().find(|&&i| self.shaders[i].opts == *opts && self.shaders[i].code == code) {
            return i;
        }
        let shader = shader::translate(stage, &code, opts)
            .unwrap_or_else(|e| fatal(format!("the {stage:?} program at {va:#x}: {e}")));
        // SAFETY: valid device; the code is SPIR-V.
        let module = check(
            unsafe {
                self.gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader.spirv), None)
            },
            "vkCreateShaderModule",
        );
        known.push(self.shaders.len());
        self.shaders.push(Compiled { opts: opts.clone(), code, module, shader });
        self.shaders.len() - 1
    }

    /// A descriptor set from the slot's pools.
    fn descriptor_set(&mut self) -> vk::DescriptorSet {
        self.begin();
        let d = &self.gpu.device;
        let s = &mut self.slots[self.current];
        loop {
            if s.pool == s.pools.len() {
                let sizes = [
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(SETS * shader::CBUFS),
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(SETS * pipeline::TEXTURES),
                ];
                let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
                // SAFETY: valid device and create info.
                s.pools.push(check(unsafe { d.create_descriptor_pool(&info, None) }, "vkCreateDescriptorPool"));
            }
            let layouts = [self.pipelines.set_layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(s.pools[s.pool]).set_layouts(&layouts);
            // SAFETY: valid pool and layout.
            match unsafe { d.allocate_descriptor_sets(&info) } {
                Ok(sets) => return sets[0],
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => s.pool += 1,
                Err(e) => fatal(format!("vkAllocateDescriptorSets: {e}")),
            }
        }
    }

    /// The descriptor set of program `i`, with the constant buffers it reads.
    fn descriptors(&mut self, i: usize, cbufs: &[(u64, u32)]) -> vk::DescriptorSet {
        let set = self.descriptor_set();
        let mask = self.shaders[i].shader.cbufs;
        let mut infos = vec![];
        for (n, &(va, size)) in cbufs.iter().enumerate() {
            if mask >> n & 1 == 0 {
                continue;
            }
            if va == 0 || size == 0 {
                fatal(format!("a program reads constant buffer {n}, which is not bound"));
            }
            // Buffers are bound with their largest size (64 KiB) past the end of their memory.
            let size = crate::gpu::mapped(va, size as u64) as u32;
            if size == 0 {
                fatal(format!("constant buffer {n} at {va:#x} is not mapped"));
            }
            let host = crate::gpu::translate(va, size as u64) as usize;
            let (buffer, offset) = self.guest(host, size as usize);
            infos.push((n as u32, [vk::DescriptorBufferInfo { buffer, offset, range: size as u64 }]));
        }
        let writes: Vec<_> = infos
            .iter()
            .map(|(n, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*n)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: a set not in use yet; valid buffers.
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        set
    }

    pub fn draw(&mut self, d: &Draw) {
        let r = d.regs;
        for (reg, what) in [(0x4bb, "the alpha test"), (0x671, "logic operations"), (0x66f, "the depth bounds test")] {
            if r[reg] & 1 != 0 {
                fatal(format!("a draw with {what} is not implemented"));
            }
        }
        if r[0x286] != 0 && r[0x286] != 0x6420 {
            fatal(format!("viewport swizzle {:#x} is not implemented", r[0x286]));
        }

        // Programs. Textures are not implemented: such draws are skipped.
        let mut attribs = [AttribType::Float; 32];
        for (i, t) in attribs.iter_mut().enumerate() {
            *t = match r[0x458 + i] >> 27 & 7 {
                3 => AttribType::Sint,
                4 => AttribType::Uint,
                _ => AttribType::Float,
            };
        }
        let minus_one = r[0x35f] == 0;
        let vo = Options { descriptor_set: 0, attribs, depth_minus_one_to_one: minus_one };
        let vi = self.shader(Stage::Vertex, d.vertex, &vo);
        let fo = Options { descriptor_set: 1, ..Default::default() };
        let fi = d.fragment.map(|va| self.shader(Stage::Fragment, va, &fo));
        let textured = |i: usize| !self.shaders[i].shader.textures.is_empty();
        if textured(vi) || fi.is_some_and(textured) {
            if d.trace {
                eprintln!("[gpu] draw skipped: its programs sample textures");
            }
            return;
        }

        // Attachments.
        let mut area = (u32::MAX, u32::MAX);
        let mut colors = vec![];
        for c in &d.colors {
            colors.push(match *c {
                Some(s) => {
                    let (_, _, kind) = color_format(s.format).unwrap();
                    let t = self.target(s);
                    t.newer = true;
                    area = (area.0.min(t.image.width), area.1.min(t.image.height));
                    (t.image.view, t.image.format, kind)
                }
                None => (vk::ImageView::null(), vk::Format::UNDEFINED, Kind::Float),
            });
        }
        let depth = d.depth.map(|s| {
            let t = self.target(s);
            t.newer = true;
            area = (area.0.min(t.image.width), area.1.min(t.image.height));
            (t.image.view, t.image.format, t.image.aspect)
        });
        if area.0 == u32::MAX {
            fatal("a draw without color or depth targets is not implemented".into());
        }
        let has = |a| depth.is_some_and(|d| d.2.contains(a));

        // Indices: copied, u8 widened to u16, the restart index made all ones; their range.
        let topology = pipeline::topology(r[0x586] & 0xffff);
        let restart = r[0x591] & 1 != 0 && pipeline::restartable(topology);
        let (count, lo, hi, index) = if d.indexed {
            let (count, first) = (r[0x5f8], r[0x5f7] as u64);
            let size = match r[0x5f6] {
                0 => 1,
                1 => 2,
                2 => 4,
                f => fatal(format!("index format {f} is not implemented")),
            };
            if count == 0 {
                return;
            }
            let bytes = count as u64 * size;
            let src = crate::gpu::translate(va_of(r[0x5f2], r[0x5f3]) + first * size, bytes) as usize;
            let src = Self::mem(src, bytes as usize);
            let wide = size.max(2) as usize;
            let (buf, off, dst) = self.stream(count as u64 * wide as u64);
            let (mut min, mut max) = (u32::MAX, 0);
            for (i, out) in dst.chunks_exact_mut(wide).take(count as usize).enumerate() {
                let mut v = match size {
                    1 => src[i] as u32,
                    2 => u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32,
                    _ => u32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()),
                };
                if restart && v == r[0x592] {
                    v = u32::MAX;
                } else {
                    min = min.min(v);
                    max = max.max(v);
                }
                out.copy_from_slice(&v.to_le_bytes()[..wide]);
            }
            if min > max {
                return;
            }
            let base = r[0x50d] as i32 as i64;
            let ty = if wide == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
            (count, min as i64 + base, max as i64 + base + 1, Some((buf, off, ty, -(min as i32))))
        } else {
            let (first, count) = (r[0x35d] as i64, r[0x35e]);
            if count == 0 {
                return;
            }
            (count, first, first + count as i64, None)
        };
        if lo < 0 {
            fatal(format!("a draw of vertices from {lo}"));
        }

        // Vertex attributes the program reads and the bindings they read from: a vertex stream,
        // or zeros (constant attributes and disabled streams).
        let reads = self.shaders[vi].shader.inputs;
        let mut streams: Vec<Option<usize>> = vec![];
        let mut extent: Vec<u64> = vec![];
        let mut attributes = vec![];
        for loc in (0..32).filter(|l| reads >> l & 1 != 0) {
            let a = r[0x458 + loc];
            let s = (a & 0x1f) as usize;
            let (stream, format, offset) = if a >> 6 & 1 != 0 || r[0x700 + 4 * s] >> 12 & 1 == 0 {
                let f = match attribs[loc] {
                    AttribType::Float => vk::Format::R32_SFLOAT,
                    AttribType::Sint => vk::Format::R32_SINT,
                    AttribType::Uint => vk::Format::R32_UINT,
                };
                (None, f, 0)
            } else {
                let (f, bytes) = pipeline::attribute_format(a);
                let offset = a >> 7 & 0x3fff;
                (Some((s, offset + bytes)), f, offset)
            };
            let key = stream.map(|s| s.0);
            let b = streams.iter().position(|&x| x == key).unwrap_or_else(|| {
                streams.push(key);
                extent.push(0);
                streams.len() - 1
            });
            if let Some((_, end)) = stream {
                extent[b] = extent[b].max(end as u64);
            }
            attributes.push((loc as u32, b as u32, format, offset));
        }
        let mut bindings = vec![];
        let mut buffers = vec![];
        let mut offsets = vec![];
        let mut strides = vec![];
        for (b, &stream) in streams.iter().enumerate() {
            let Some(s) = stream else {
                bindings.push(false);
                buffers.push(self.zero.buffer);
                offsets.push(0);
                strides.push(0);
                continue;
            };
            let v = &r[0x700 + 4 * s..];
            let (stride, addr) = (v[0] as u64 & 0xfff, va_of(v[1], v[2]));
            let limit = va_of(r[0x7c0 + 2 * s], r[0x7c1 + 2 * s]);
            let instanced = r[0x620 + s] & 1 != 0;
            if instanced && v[3] != 1 {
                fatal(format!("vertex stream {s} advances every {} instances, which is not implemented", v[3]));
            }
            // Per vertex from vertex `lo`; per instance from the base instance.
            let (first, n) =
                if instanced { (r[0x50e] as u64, d.instances as u64) } else { (lo as u64, (hi - lo) as u64) };
            let start = addr + first * stride;
            let end = (start + (n - 1) * stride + extent[b]).min(limit + 1);
            let end = start + crate::gpu::mapped(start, end.saturating_sub(start));
            bindings.push(instanced);
            if end <= start {
                buffers.push(self.zero.buffer);
                offsets.push(0);
                strides.push(0);
                continue;
            }
            let host = crate::gpu::translate(start, end - start) as usize;
            let (buf, off) = self.guest(host, (end - start) as usize);
            buffers.push(buf);
            offsets.push(off);
            strides.push(stride);
        }

        let sets: Vec<_> = [Some((vi, 0)), fi.map(|f| (f, 1))]
            .into_iter()
            .flatten()
            .map(|(i, stage)| self.descriptors(i, &d.cbufs[stage]))
            .collect();

        // The pipeline.
        let mut key = Key {
            vertex: self.shaders[vi].module,
            fragment: fi.map(|f| self.shaders[f].module),
            bindings,
            attributes,
            class: pipeline::topology_class(topology),
            polygon: Key::polygon_mode(r),
            colors: colors.iter().map(|c| c.1).collect(),
            blends: vec![],
            depth: if has(vk::ImageAspectFlags::DEPTH) { depth.unwrap().1 } else { vk::Format::UNDEFINED },
            stencil: if has(vk::ImageAspectFlags::STENCIL) { depth.unwrap().1 } else { vk::Format::UNDEFINED },
        };
        let blends: Vec<_> = colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let b = pipeline::blend_attachment(r, i);
                // Integer formats do not blend.
                if c.2 == Kind::Float || c.1 == vk::Format::UNDEFINED { b } else { b.blend_enable(false) }
            })
            .collect();
        key.set_blends(&blends);
        let pipe = self.pipelines.get(&self.gpu, &key);

        // The dynamic rendering, unless the last draw's is still open.
        let pass = Pass { colors: colors.iter().map(|c| c.0).collect(), depth: depth.map(|d| (d.0, d.2)), area };
        let dev = self.gpu.device.clone();
        if self.pass.as_ref() != Some(&pass) {
            self.barrier();
            let c = self.cmd();
            let att = |view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            };
            let catt: Vec<_> = pass.colors.iter().map(|&v| att(v)).collect();
            let datt = att(depth.map_or(vk::ImageView::null(), |d| d.0));
            let mut info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D { width: area.0, height: area.1 },
                })
                .layer_count(1)
                .color_attachments(&catt);
            if has(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&datt);
            }
            if has(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&datt);
            }
            // SAFETY: recording, with valid attachments in GENERAL.
            unsafe { dev.cmd_begin_rendering(c, &info) };
            self.pass = Some(pass);
        }
        let c = self.slots[self.current].cmd;

        // Viewport 0 and scissor 0. With the origin at the lower left, both are flipped by the
        // surface clip's height.
        let f = |i: usize| f32::from_bits(r[i]);
        let (sx, sy, sz, tx, ty, tz) = (f(0x280), f(0x281), f(0x282), f(0x283), f(0x284), f(0x285));
        let clip_h = (r[0x3fe] >> 16) as f32;
        let lower_left = r[0x4eb] & 1 != 0;
        let (x, w) = (tx - sx, 2.0 * sx);
        let (mut y, mut h) = (ty - sy, 2.0 * sy);
        if lower_left {
            if sy < 0.0 && y >= clip_h {
                y = clip_h - y;
            } else {
                y += clip_h;
            }
            h = -h;
        }
        let reduce = if minus_one { 1.0 } else { 0.0 };
        let viewport = vk::Viewport {
            x,
            y,
            width: if w != 0.0 { w } else { 1.0 },
            height: if h != 0.0 { h } else { 1.0 },
            min_depth: (tz - sz * reduce).clamp(0.0, 1.0),
            max_depth: (tz + sz).clamp(0.0, 1.0),
        };
        let mut scissor = [0, 0, area.0, area.1];
        if r[0x380] & 1 != 0 {
            let (x0, x1, mut y0, mut y1) = (r[0x381] & 0xffff, r[0x381] >> 16, r[0x382] & 0xffff, r[0x382] >> 16);
            if lower_left {
                let ch = r[0x3fe] >> 16;
                (y0, y1) = (ch.saturating_sub(y1), ch.saturating_sub(y0));
            }
            scissor = [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)];
        }
        let scissor = vk::Rect2D {
            offset: vk::Offset2D {
                x: scissor[0].min(i32::MAX as u32) as i32,
                y: scissor[1].min(i32::MAX as u32) as i32,
            },
            extent: vk::Extent2D { width: scissor[2].min(1 << 16), height: scissor[3].min(1 << 16) },
        };

        let depth_test = has(vk::ImageAspectFlags::DEPTH) && r[0x4b3] & 1 != 0;
        let stencil_test = has(vk::ImageAspectFlags::STENCIL) && r[0x4e0] & 1 != 0;
        let bias_enable = match key.class {
            vk::PrimitiveTopology::POINT_LIST => r[0x370],
            vk::PrimitiveTopology::LINE_LIST => r[0x371],
            _ => r[0x372],
        } & 1
            != 0;
        let bias_clamp = f(0x61f);
        if bias_enable && bias_clamp != 0.0 && self.gpu.features.depth_bias_clamp == 0 {
            fatal(format!("{} cannot clamp depth bias", self.gpu.name));
        }

        // SAFETY: recording inside the rendering; the pipeline matches its attachments, and what
        // the draw reads lives until the slot is done.
        unsafe {
            dev.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipe);
            dev.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::GRAPHICS, self.pipelines.layout, 0, &sets, &[]);
            if !buffers.is_empty() {
                dev.cmd_bind_vertex_buffers2(c, 0, &buffers, &offsets, None, Some(&strides));
            }
            dev.cmd_set_viewport(c, 0, &[viewport]);
            dev.cmd_set_scissor(c, 0, &[scissor]);
            dev.cmd_set_line_width(c, 1.0);
            dev.cmd_set_primitive_topology(c, topology);
            dev.cmd_set_primitive_restart_enable(c, restart);
            dev.cmd_set_cull_mode(c, pipeline::cull_mode(r[0x646], r[0x648]));
            dev.cmd_set_front_face(c, pipeline::front_face(r[0x647], r[0x4eb]));
            dev.cmd_set_depth_test_enable(c, depth_test);
            dev.cmd_set_depth_write_enable(c, depth_test && r[0x4ba] & 1 != 0);
            dev.cmd_set_depth_compare_op(
                c,
                if depth_test { pipeline::compare(r[0x4c3]) } else { vk::CompareOp::ALWAYS },
            );
            dev.cmd_set_depth_bias_enable(c, bias_enable);
            dev.cmd_set_depth_bias(
                c,
                f(0x56f) / 2.0,
                if self.gpu.features.depth_bias_clamp != 0 { bias_clamp } else { 0.0 },
                f(0x55b),
            );
            dev.cmd_set_blend_constants(c, &[f(0x4c7), f(0x4c8), f(0x4c9), f(0x4ca)]);
            dev.cmd_set_stencil_test_enable(c, stencil_test);
            // Front: ops 0x4e1-0x4e4, reference 0x4e5, compare mask 0x4e6, write mask 0x4e7.
            // Back, with two-sided stencil (0x565): ops 0x566-0x569, reference, write and compare
            // masks 0x3d5-0x3d7.
            let two = r[0x565] & 1 != 0;
            let faces = [
                (vk::StencilFaceFlags::FRONT, 0x4e1, [0x4e5, 0x4e6, 0x4e7]),
                (
                    vk::StencilFaceFlags::BACK,
                    if two { 0x566 } else { 0x4e1 },
                    if two { [0x3d5, 0x3d7, 0x3d6] } else { [0x4e5, 0x4e6, 0x4e7] },
                ),
            ];
            for (face, ops, [reference, compare_mask, write_mask]) in faces {
                if stencil_test {
                    dev.cmd_set_stencil_op(
                        c,
                        face,
                        pipeline::stencil_op(r[ops]),
                        pipeline::stencil_op(r[ops + 2]),
                        pipeline::stencil_op(r[ops + 1]),
                        pipeline::compare(r[ops + 3]),
                    );
                } else {
                    let k = vk::StencilOp::KEEP;
                    dev.cmd_set_stencil_op(c, face, k, k, k, vk::CompareOp::ALWAYS);
                }
                dev.cmd_set_stencil_reference(c, face, r[reference] & 0xff);
                dev.cmd_set_stencil_compare_mask(c, face, r[compare_mask] & 0xff);
                dev.cmd_set_stencil_write_mask(c, face, r[write_mask] & 0xff);
            }
            match index {
                Some((buf, off, ty, vertex_offset)) => {
                    dev.cmd_bind_index_buffer(c, buf, off, ty);
                    dev.cmd_draw_indexed(c, count, d.instances, 0, vertex_offset, 0);
                }
                None => dev.cmd_draw(c, count, d.instances, 0, 0),
            }
        }
        if d.trace {
            eprintln!(
                "[gpu] draw {topology:?} {count} x{} {} vertices {lo}..{hi}, area {area:?}",
                d.instances,
                if d.indexed { "indexed" } else { "direct" }
            );
        }
    }
}

fn va_of(hi: u32, lo: u32) -> u64 {
    ((hi & 0xff) as u64) << 32 | lo as u64
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.finish();
        self.targets.clear();
        let g = self.gpu.clone();
        self.pipelines.destroy(&g);
        // SAFETY: the GPU is done with everything.
        unsafe {
            for c in self.shaders.drain(..) {
                g.device.destroy_shader_module(c.module, None);
            }
            for s in self.slots.drain(..) {
                self.gpu.device.destroy_fence(s.fence, None);
                for p in s.pools {
                    self.gpu.device.destroy_descriptor_pool(p, None);
                }
            }
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}
