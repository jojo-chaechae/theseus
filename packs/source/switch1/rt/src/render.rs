//! The GPU's rendering on the host's, through Vulkan. The command processor ([`crate::gpu`])
//! decodes the 3D engine's registers into [`Surface`]s and operations; this module does them.
//!
//! A surface the GPU renders to lives in a host image ([`Target`]), found by its guest memory's
//! host address. A new target starts with what guest memory holds; after the GPU writes it, guest
//! memory is out of date until something reads it through [`Renderer::flush`] (vi, to show a
//! frame). Writes to guest memory by the CPU or by copies after a target is made are not seen by
//! it, and depth buffers never go back to guest memory (docs/dev/debt.md).
//!
//! Work is recorded into a command buffer and submitted at the end of each submission, or when a
//! flush needs it done. Every target stays in the GENERAL layout, and each operation is fenced off
//! from the one before by a full memory barrier.

use crate::gpu::fatal;
use std::collections::HashMap;
use std::sync::Arc;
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

/// A command buffer, its fence, and what it uses that has to live until it is done.
struct Slot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    keep: Vec<Buffer>,
}

pub struct Renderer {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    current: usize,
    recording: bool,
    targets: HashMap<usize, Target>,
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
                })
                .collect();
            (pool, slots)
        };
        Renderer { gpu, pool, slots, current: 0, recording: false, targets: HashMap::new() }
    }

    /// The command buffer being recorded, begun if it was not.
    fn cmd(&mut self) -> vk::CommandBuffer {
        let d = &self.gpu.device;
        let s = &mut self.slots[self.current];
        if !self.recording {
            // SAFETY: the slot's last submission is waited for before its buffer is reused.
            unsafe {
                check(d.wait_for_fences(&[s.fence], true, u64::MAX), "vkWaitForFences");
                s.keep.clear();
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
        if !self.recording {
            return;
        }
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
            for h in stale {
                self.targets.remove(&h);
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
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.finish();
        self.targets.clear();
        // SAFETY: the GPU is done with everything.
        unsafe {
            for s in self.slots.drain(..) {
                self.gpu.device.destroy_fence(s.fence, None);
            }
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}
