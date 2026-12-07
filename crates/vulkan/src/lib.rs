//! The host GPU through Vulkan. [`Gpu`] holds the instance, device and queue; [`Presenter`] shows
//! frames on a window's surface: each frame is uploaded as RGBA8 pixels and scaled, keeping its
//! aspect ratio, onto the swapchain image with a blit.

use ash::vk::Handle;
use ash::{khr, vk};
use std::ffi::c_char;

pub type Result<T> = std::result::Result<T, String>;

fn vkerr(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e}")
}

pub struct Gpu {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pub name: String,
}

impl Gpu {
    /// Opens the first device whose queue can draw, copy and (with a surface) present.
    /// `extensions` are instance extensions the surface needs; `surface` creates it from the raw
    /// instance handle.
    pub fn new(extensions: &[*const c_char], surface: Option<&dyn Fn(u64) -> Result<u64>>) -> Result<Gpu> {
        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("loading Vulkan: {e}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"theseus")
            .engine_name(c"theseus")
            .api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(extensions);
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(vkerr("vkCreateInstance"))?;
        let surface_fn = khr::surface::Instance::new(&entry, &instance);
        let surface = match surface {
            Some(f) => vk::SurfaceKHR::from_raw(f(instance.handle().as_raw())?),
            None => vk::SurfaceKHR::null(),
        };
        // SAFETY: valid instance.
        let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vkerr("vkEnumeratePhysicalDevices"))?;
        let mut pick = None;
        for &pd in &devices {
            // SAFETY: valid physical device.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let fams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (i, f) in fams.iter().enumerate() {
                if !f.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    continue;
                }
                let present = surface == vk::SurfaceKHR::null()
                    || unsafe { surface_fn.get_physical_device_surface_support(pd, i as u32, surface) }
                        .unwrap_or(false);
                if present {
                    let rank = match props.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                        _ => 2,
                    };
                    if pick.as_ref().is_none_or(|(r, _, _, _)| rank < *r) {
                        let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
                        pick = Some((rank, pd, i as u32, name));
                    }
                    break;
                }
            }
        }
        let (_, physical, family, name) = pick.ok_or("no Vulkan device can draw to this window")?;
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let dext: Vec<*const c_char> =
            if surface == vk::SurfaceKHR::null() { vec![] } else { vec![khr::swapchain::NAME.as_ptr()] };
        let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).enabled_extension_names(&dext);
        // SAFETY: valid create info.
        let device = unsafe { instance.create_device(physical, &dinfo, None) }.map_err(vkerr("vkCreateDevice"))?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        Ok(Gpu { _entry: entry, instance, physical, device, queue, family, surface_fn, surface, name })
    }

    /// A memory type index with the given properties among `bits`.
    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Result<u32> {
        // SAFETY: valid physical device.
        let mp = unsafe { self.instance.get_physical_device_memory_properties(self.physical) };
        (0..mp.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want))
            .ok_or_else(|| format!("no Vulkan memory type {want:?}"))
    }
}

struct Upload {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    width: u32,
    height: u32,
}

/// Shows frames on the surface the [`Gpu`] was opened with.
pub struct Presenter {
    gpu: Gpu,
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
    upload: Option<Upload>,
    stale: bool,
}

// The presenter is used by one thread at a time; the raw pointer is its own mapped memory.
unsafe impl Send for Presenter {}

impl Presenter {
    pub fn new(gpu: Gpu, width: u32, height: u32) -> Result<Presenter> {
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

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Marks the swapchain for rebuilding before the next frame (the window was resized).
    pub fn resized(&mut self) {
        self.stale = true;
    }

    fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        let g = &self.gpu;
        // SAFETY: valid handles; the device is idle before the old swapchain goes.
        unsafe {
            g.device.device_wait_idle().map_err(vkerr("vkDeviceWaitIdle"))?;
            let caps = g
                .surface_fn
                .get_physical_device_surface_capabilities(g.physical, g.surface)
                .map_err(vkerr("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;
            if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                return Err("the window's surface cannot be a copy destination".into());
            }
            let formats = g
                .surface_fn
                .get_physical_device_surface_formats(g.physical, g.surface)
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
            let modes = g
                .surface_fn
                .get_physical_device_surface_present_modes(g.physical, g.surface)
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
                .surface(g.surface)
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

    fn upload_for(&mut self, width: u32, height: u32) -> Result<&Upload> {
        if self.upload.as_ref().is_some_and(|u| u.width == width && u.height == height) {
            return Ok(self.upload.as_ref().unwrap());
        }
        let d = &self.gpu.device;
        // SAFETY: valid device; the old upload is unused once the fence has signalled.
        unsafe {
            if let Some(u) = self.upload.take() {
                d.destroy_buffer(u.buffer, None);
                d.free_memory(u.memory, None);
                d.destroy_image(u.image, None);
                d.free_memory(u.image_memory, None);
            }
            let size = width as u64 * height as u64 * 4;
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC),
                    None,
                )
                .map_err(vkerr("vkCreateBuffer"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let ty = self.gpu.memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty),
                    None,
                )
                .map_err(vkerr("vkAllocateMemory"))?;
            d.bind_buffer_memory(buffer, memory, 0).map_err(vkerr("vkBindBufferMemory"))?;
            let ptr =
                d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()).map_err(vkerr("vkMapMemory"))? as *mut u8;
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC),
                    None,
                )
                .map_err(vkerr("vkCreateImage"))?;
            let req = d.get_image_memory_requirements(image);
            let ty = self.gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            let image_memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty),
                    None,
                )
                .map_err(vkerr("vkAllocateMemory"))?;
            d.bind_image_memory(image, image_memory, 0).map_err(vkerr("vkBindImageMemory"))?;
            self.upload = Some(Upload { buffer, memory, ptr, size, image, image_memory, width, height });
        }
        Ok(self.upload.as_ref().unwrap())
    }

    /// Shows one frame of RGBA8 pixels, `width * height * 4` bytes, row after row. A frame the
    /// surface cannot take right now (minimised, being resized) is dropped.
    pub fn present(&mut self, pixels: &[u8], width: u32, height: u32, window: (u32, u32)) -> Result<()> {
        if pixels.len() as u64 != width as u64 * height as u64 * 4 {
            return Err(format!("frame of {} bytes for {width}x{height}", pixels.len()));
        }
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
        let u = self.upload_for(width, height)?;
        let (src, buffer) = (u.image, u.buffer);
        // SAFETY: the mapped buffer is `size` bytes and not in use (fence signalled).
        unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), u.ptr, u.size as usize) };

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
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                t,
                vk::DependencyFlags::empty(),
                &[],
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
            d.cmd_copy_buffer_to_image(
                c,
                buffer,
                src,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
            );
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
                        .src_offsets([
                            vk::Offset3D::default(),
                            vk::Offset3D { x: width as i32, y: height as i32, z: 1 },
                        ])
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
            d.queue_submit(self.gpu.queue, &[submit], self.fence).map_err(vkerr("vkQueueSubmit"))?;
            let chains = [self.swapchain];
            let indices = [index];
            let info =
                vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&chains).image_indices(&indices);
            match self.swapchain_fn.queue_present(self.gpu.queue, &info) {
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
            if let Some(u) = self.upload.take() {
                d.destroy_buffer(u.buffer, None);
                d.free_memory(u.memory, None);
                d.destroy_image(u.image, None);
                d.free_memory(u.image_memory, None);
            }
            for s in self.rendered.drain(..) {
                d.destroy_semaphore(s, None);
            }
            d.destroy_semaphore(self.acquired, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the objects made on the device are gone (Presenter drops its own first).
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_fn.destroy_surface(self.surface, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
