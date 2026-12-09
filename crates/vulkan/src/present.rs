//! Frames on a window's surface: each frame is uploaded as RGBA8 pixels (or copied from an image
//! on the device) and scaled, keeping its aspect ratio, onto the swapchain image with a blit.

use crate::{Buffer, Gpu, Image, Result, vkerr};
use ash::vk::Handle;
use ash::{khr, vk};
use std::sync::Arc;

/// What a frame comes from.
#[derive(Clone, Copy)]
enum Source<'a> {
    Pixels(&'a [u8]),
    Image(vk::Image, i32, i32),
}

/// Shows frames on a window's surface.
pub struct Presenter {
    gpu: Arc<Gpu>,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain_fn: khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquired: vk::Semaphore,
    rendered: Vec<vk::Semaphore>,
    upload: Option<(Buffer, Image)>,
    stale: bool,
}

// The presenter is used by one thread at a time.
unsafe impl Send for Presenter {}

impl Presenter {
    /// Takes over `surface` (a raw VkSurfaceKHR made on the GPU's instance) and makes a swapchain
    /// of `width` x `height` for it.
    pub fn new(gpu: Arc<Gpu>, surface: u64, width: u32, height: u32) -> Result<Presenter> {
        let surface = vk::SurfaceKHR::from_raw(surface);
        let (Some(surface_fn), true) = (gpu.surface_fn.clone(), gpu.swapchain) else {
            return Err(format!("{} cannot present to a window (no VK_KHR_surface or VK_KHR_swapchain)", gpu.name));
        };
        // SAFETY: valid physical device and surface.
        let ok = unsafe { surface_fn.get_physical_device_surface_support(gpu.physical, gpu.family, surface) };
        if !ok.unwrap_or(false) {
            // SAFETY: the surface is ours and unused.
            unsafe { surface_fn.destroy_surface(surface, None) };
            return Err(format!("{} cannot present to this window (THESEUS_GPU picks another device)", gpu.name));
        }
        let swapchain_fn = khr::swapchain::Device::new(&gpu.instance, &gpu.device);
        let d = &gpu.device;
        // SAFETY: valid device and create infos throughout.
        let (pool, cmd, fence, acquired) = unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vkerr("vkCreateCommandPool"))?;
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                )
                .map_err(vkerr("vkAllocateCommandBuffers"))?[0];
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
                .map_err(vkerr("vkCreateFence"))?;
            let acquired =
                d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vkerr("vkCreateSemaphore"))?;
            (pool, cmd, fence, acquired)
        };
        let mut p = Presenter {
            gpu,
            surface_fn,
            surface,
            swapchain_fn,
            swapchain: vk::SwapchainKHR::null(),
            images: vec![],
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pool,
            cmd,
            fence,
            acquired,
            rendered: vec![],
            upload: None,
            stale: true,
        };
        p.recreate(width, height)?;
        Ok(p)
    }

    /// Marks the swapchain for rebuilding before the next frame (the window was resized).
    pub fn resized(&mut self) {
        self.stale = true;
    }

    fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        let (g, sf, surface) = (&self.gpu, &self.surface_fn, self.surface);
        // SAFETY: valid handles; the device is idle before the old swapchain goes.
        unsafe {
            g.device.device_wait_idle().map_err(vkerr("vkDeviceWaitIdle"))?;
            let caps = sf
                .get_physical_device_surface_capabilities(g.physical, surface)
                .map_err(vkerr("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;
            if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                return Err("the window's surface cannot be a copy destination".into());
            }
            let formats = sf
                .get_physical_device_surface_formats(g.physical, surface)
                .map_err(vkerr("vkGetPhysicalDeviceSurfaceFormatsKHR"))?;
            let fmt = formats
                .iter()
                .find(|f| {
                    matches!(f.format, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM)
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .or(formats.first())
                .copied()
                .ok_or("the window's surface has no formats")?;
            let modes = sf
                .get_physical_device_surface_present_modes(g.physical, surface)
                .map_err(vkerr("vkGetPhysicalDeviceSurfacePresentModesKHR"))?;
            let mode = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
                .into_iter()
                .find(|m| modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO);
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let old = self.swapchain;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(count)
                .image_format(fmt.format)
                .image_color_space(fmt.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            self.swapchain = self.swapchain_fn.create_swapchain(&info, None).map_err(vkerr("vkCreateSwapchainKHR"))?;
            if old != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(old, None);
            }
            self.images =
                self.swapchain_fn.get_swapchain_images(self.swapchain).map_err(vkerr("vkGetSwapchainImagesKHR"))?;
            for s in self.rendered.drain(..) {
                g.device.destroy_semaphore(s, None);
            }
            for _ in &self.images {
                self.rendered.push(
                    g.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .map_err(vkerr("vkCreateSemaphore"))?,
                );
            }
            self.format = fmt.format;
            self.extent = extent;
        }
        self.stale = false;
        Ok(())
    }

    fn upload_for(&mut self, width: u32, height: u32) -> Result<&mut (Buffer, Image)> {
        if !self.upload.as_ref().is_some_and(|(_, i)| i.width == width && i.height == height) {
            // The old upload is unused once the fence has signalled.
            self.upload = None;
            let buffer = Buffer::new(&self.gpu, width as u64 * height as u64 * 4, vk::BufferUsageFlags::TRANSFER_SRC)?;
            let image = Image::new(
                &self.gpu,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                width,
                height,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            self.upload = Some((buffer, image));
        }
        Ok(self.upload.as_mut().unwrap())
    }

    /// Shows one frame of RGBA8 pixels, `width * height * 4` bytes, row after row, upside down
    /// with `flip_v`. A frame the surface cannot take right now (minimised, being resized) is
    /// dropped.
    pub fn present(&mut self, pixels: &[u8], width: u32, height: u32, window: (u32, u32), flip_v: bool) -> Result<()> {
        if pixels.len() as u64 != width as u64 * height as u64 * 4 {
            return Err(format!("frame of {} bytes for {width}x{height}", pixels.len()));
        }
        self.show(Source::Pixels(pixels), width, height, window, flip_v)
    }

    /// Shows `width` x `height` texels at (`x`, `y`) of `image`, a color image of four bytes per
    /// texel in GENERAL layout that earlier submissions to the queue wrote; its bytes are shown
    /// as RGBA8, upside down with `flip_v`. Returns once the image has been read.
    pub fn present_image(
        &mut self,
        image: vk::Image,
        (x, y): (u32, u32),
        width: u32,
        height: u32,
        window: (u32, u32),
        flip_v: bool,
    ) -> Result<()> {
        self.show(Source::Image(image, x as i32, y as i32), width, height, window, flip_v)?;
        // SAFETY: a valid fence.
        unsafe { self.gpu.device.wait_for_fences(&[self.fence], true, u64::MAX) }.map_err(vkerr("vkWaitForFences"))
    }

    fn show(&mut self, source: Source, width: u32, height: u32, window: (u32, u32), flip_v: bool) -> Result<()> {
        if window.0 == 0 || window.1 == 0 {
            return Ok(());
        }
        let d = self.gpu.device.clone();
        // SAFETY: the fence guards the command buffer and the upload memory.
        unsafe { d.wait_for_fences(&[self.fence], true, u64::MAX) }.map_err(vkerr("vkWaitForFences"))?;
        if self.stale {
            self.recreate(window.0, window.1)?;
        }
        // SAFETY: valid swapchain and semaphore.
        let index = match unsafe {
            self.swapchain_fn.acquire_next_image(self.swapchain, u64::MAX, self.acquired, vk::Fence::null())
        } {
            Ok((i, suboptimal)) => {
                self.stale |= suboptimal;
                i
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                return Ok(());
            }
            Err(e) => return Err(format!("vkAcquireNextImageKHR: {e}")),
        };
        let (dst, extent) = (self.images[index as usize], self.extent);
        let rendered = self.rendered[index as usize];
        let (b, i) = self.upload_for(width, height)?;
        if let Source::Pixels(pixels) = source {
            b.bytes().copy_from_slice(pixels);
        }
        let (src, buffer) = (i.image, b.buffer);

        // The frame, scaled to fit and centred; the rest of the window is black.
        let scale = (extent.width as f64 / width as f64).min(extent.height as f64 / height as f64);
        let (w, h) = ((width as f64 * scale) as i32, (height as f64 * scale) as i32);
        let (x, y) = ((extent.width as i32 - w) / 2, (extent.height as i32 - h) / 2);
        let color =
            vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let barrier = |img, from, to, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .image(img)
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(color)
        };
        let c = self.cmd;
        let t = vk::PipelineStageFlags::TRANSFER;
        // SAFETY: recording into the idle command buffer with valid handles.
        unsafe {
            d.reset_fences(&[self.fence]).map_err(vkerr("vkResetFences"))?;
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(vkerr("vkBeginCommandBuffer"))?;
            // After everything submitted before: a source image is written by earlier submissions.
            let written = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::ALL_COMMANDS,
                t,
                vk::DependencyFlags::empty(),
                &[written],
                &[],
                &[
                    barrier(
                        src,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                    barrier(
                        dst,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ],
            );
            let size = vk::Extent3D { width, height, depth: 1 };
            match source {
                Source::Pixels(_) => d.cmd_copy_buffer_to_image(
                    c,
                    buffer,
                    src,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default().image_subresource(layers).image_extent(size)],
                ),
                // A copy keeps the bytes (an sRGB image's are not decoded), unlike a blit.
                Source::Image(image, sx, sy) => d.cmd_copy_image(
                    c,
                    image,
                    vk::ImageLayout::GENERAL,
                    src,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageCopy::default()
                        .src_subresource(layers)
                        .src_offset(vk::Offset3D { x: sx, y: sy, z: 0 })
                        .dst_subresource(layers)
                        .extent(size)],
                ),
            }
            d.cmd_clear_color_image(
                c,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                &[color],
            );
            d.cmd_pipeline_barrier(
                c,
                t,
                t,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        src,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                    barrier(
                        dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ],
            );
            if w > 0 && h > 0 {
                d.cmd_blit_image(
                    c,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageBlit::default()
                        .src_subresource(layers)
                        .src_offsets(if flip_v {
                            [
                                vk::Offset3D { x: 0, y: height as i32, z: 0 },
                                vk::Offset3D { x: width as i32, y: 0, z: 1 },
                            ]
                        } else {
                            [vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }]
                        })
                        .dst_subresource(layers)
                        .dst_offsets([vk::Offset3D { x, y, z: 0 }, vk::Offset3D { x: x + w, y: y + h, z: 1 }])],
                    vk::Filter::LINEAR,
                );
            }
            d.cmd_pipeline_barrier(
                c,
                t,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                )],
            );
            d.end_command_buffer(c).map_err(vkerr("vkEndCommandBuffer"))?;
            let waits = [self.acquired];
            let stages = [t];
            let signals = [rendered];
            let cmds = [c];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signals);
            self.gpu.submit(&[submit], self.fence)?;
            let chains = [self.swapchain];
            let indices = [index];
            let info =
                vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&chains).image_indices(&indices);
            match self.gpu.with_queue(|q| self.swapchain_fn.queue_present(q, &info)) {
                Ok(suboptimal) => self.stale |= suboptimal,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
                Err(e) => return Err(format!("vkQueuePresentKHR: {e}")),
            }
        }
        Ok(())
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        // SAFETY: everything here was created on this device, which is idle first.
        unsafe {
            let _ = d.device_wait_idle();
            self.upload = None;
            for s in self.rendered.drain(..) {
                d.destroy_semaphore(s, None);
            }
            d.destroy_semaphore(self.acquired, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}
