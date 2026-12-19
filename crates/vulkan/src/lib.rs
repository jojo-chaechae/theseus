//! The host GPU through Vulkan. [`Gpu`] holds the instance, device and queue and is shared
//! ([`std::sync::Arc`]) by everything that uses it: it opens without a window, so work runs
//! headless as well. [`Buffer`] and [`Image`] are memory on it. [`Presenter`] shows frames on a
//! window's surface.
//!
//! Vulkan 1.3 is required: drawing uses dynamic rendering.

use ash::{ext, khr, vk};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Device memory allocations made (imports of host memory not counted), for profiling.
pub static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
/// Their bytes.
pub static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

mod present;
pub use ash;
pub use present::Presenter;

pub type Result<T> = std::result::Result<T, String>;

pub fn vkerr(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e}")
}

fn custom_border_color_supported(extension: bool, feature_query: bool, colors: bool, without_format: bool) -> bool {
    extension && feature_query && colors && without_format
}

pub struct Gpu {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    queue: Mutex<vk::Queue>,
    pub family: u32,
    /// VK_KHR_surface, when the instance has it.
    surface_fn: Option<khr::surface::Instance>,
    /// The device has VK_KHR_swapchain.
    swapchain: bool,
    pub name: String,
    /// The optional core features turned on.
    pub features: vk::PhysicalDeviceFeatures,
    /// Samplers can mirror once and clamp to the edge (Vulkan 1.2's samplerMirrorClampToEdge).
    pub mirror_clamp_to_edge: bool,
    /// Samplers can have any border colour (VK_EXT_custom_border_color, without a format).
    pub custom_border_color: bool,
    /// The most anisotropy a sampler may ask for.
    pub max_anisotropy: f32,
    /// VK_EXT_external_memory_host, when the device has it, and the alignment of what it imports.
    host_memory: Option<(ext::external_memory_host::Device, u64)>,
}

impl Gpu {
    /// Opens a Vulkan 1.3 device with a queue that can draw and copy, preferring a discrete GPU;
    /// `THESEUS_GPU=<text>` picks the first whose name contains the text instead. The instance
    /// gets every window-system surface extension there is, so a [`Presenter`] can be made later.
    pub fn new() -> Result<Gpu> {
        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("loading Vulkan: {e}"))?;
        // SAFETY: a valid entry.
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(vkerr("vkEnumerateInstanceExtensionProperties"))?;
        let names: Vec<&CStr> = available.iter().filter_map(|e| e.extension_name_as_c_str().ok()).collect();
        let surface = names.contains(&khr::surface::NAME);
        let ext: Vec<*const c_char> =
            names.iter().filter(|n| surface && n.to_bytes().ends_with(b"_surface")).map(|n| n.as_ptr()).collect();
        let app = vk::ApplicationInfo::default()
            .application_name(c"theseus")
            .engine_name(c"theseus")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&ext);
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(vkerr("vkCreateInstance"))?;
        let surface_fn = surface.then(|| khr::surface::Instance::new(&entry, &instance));

        let want = std::env::var("THESEUS_GPU").ok();
        // SAFETY: valid instance.
        let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vkerr("vkEnumeratePhysicalDevices"))?;
        let mut pick = None;
        let mut seen = vec![];
        for &pd in &devices {
            // SAFETY: valid physical device.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            seen.push(name.clone());
            if props.api_version < vk::API_VERSION_1_3 || want.as_ref().is_some_and(|w| !name.contains(w.as_str())) {
                continue;
            }
            // SAFETY: valid physical device.
            let fams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(family) = fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS)) else {
                continue;
            };
            let rank = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                _ => 2,
            };
            if pick.as_ref().is_none_or(|(r, _, _, _)| rank < *r) {
                pick = Some((rank, pd, family as u32, name));
            }
        }
        let Some((_, physical, family, name)) = pick else {
            // SAFETY: nothing was made on the instance.
            unsafe { instance.destroy_instance(None) };
            return Err(match want {
                Some(w) => format!("no Vulkan 1.3 device named like {w:?} (there are {seen:?})"),
                None => format!("no Vulkan 1.3 device can draw (there are {seen:?})"),
            });
        };

        // SAFETY: valid physical device.
        let dext = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(vkerr("vkEnumerateDeviceExtensionProperties"))?;
        let available_ext = |name: &CStr| dext.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name));
        let swapchain = surface && available_ext(khr::swapchain::NAME);
        let mut custom_border_color = available_ext(ext::custom_border_color::NAME);
        if custom_border_color {
            let mut cb = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut cb);
            // SAFETY: valid physical device and query chain.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
            custom_border_color = cb.custom_border_colors != 0 && cb.custom_border_color_without_format != 0;
        }
        let mut dext: Vec<*const c_char> = if swapchain { vec![khr::swapchain::NAME.as_ptr()] } else { vec![] };
        if custom_border_color {
            dext.push(ext::custom_border_color::NAME.as_ptr());
        }
        let host_memory = available_ext(ext::external_memory_host::NAME);
        if host_memory {
            dext.push(ext::external_memory_host::NAME.as_ptr());
        }
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        // Optional features the device has are turned on; dynamic rendering is required.
        // SAFETY: valid physical device.
        let have = unsafe { instance.get_physical_device_features(physical) };
        let features = vk::PhysicalDeviceFeatures {
            independent_blend: have.independent_blend,
            dual_src_blend: have.dual_src_blend,
            logic_op: have.logic_op,
            fill_mode_non_solid: have.fill_mode_non_solid,
            depth_clamp: have.depth_clamp,
            depth_bias_clamp: have.depth_bias_clamp,
            depth_bounds: have.depth_bounds,
            wide_lines: have.wide_lines,
            large_points: have.large_points,
            sampler_anisotropy: have.sampler_anisotropy,
            texture_compression_bc: have.texture_compression_bc,
            texture_compression_astc_ldr: have.texture_compression_astc_ldr,
            shader_clip_distance: have.shader_clip_distance,
            shader_cull_distance: have.shader_cull_distance,
            image_cube_array: have.image_cube_array,
            shader_float64: have.shader_float64,
            ..Default::default()
        };
        let mirror_clamp_to_edge = {
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
            // SAFETY: valid physical device and query chain.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
            v12.sampler_mirror_clamp_to_edge != 0
        };
        // SAFETY: valid physical device.
        let max_anisotropy = unsafe { instance.get_physical_device_properties(physical) }.limits.max_sampler_anisotropy;
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(mirror_clamp_to_edge)
            .timeline_semaphore(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut cbf = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(custom_border_color)
            .custom_border_color_without_format(custom_border_color);
        let mut dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&dext)
            .enabled_features(&features)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        if custom_border_color {
            dinfo = dinfo.push_next(&mut cbf);
        }
        // SAFETY: valid create info.
        let device = unsafe { instance.create_device(physical, &dinfo, None) }.map_err(vkerr("vkCreateDevice"))?;
        // SAFETY: the queue the device was made with.
        let queue = Mutex::new(unsafe { device.get_device_queue(family, 0) });
        let host_memory = host_memory.then(|| {
            let mut p = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
            // SAFETY: valid physical device and query chain.
            unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
            (ext::external_memory_host::Device::new(&instance, &device), p.min_imported_host_pointer_alignment)
        });
        Ok(Gpu {
            _entry: entry,
            instance,
            physical,
            device,
            queue,
            family,
            surface_fn,
            swapchain,
            name,
            features,
            mirror_clamp_to_edge,
            custom_border_color,
            max_anisotropy,
            host_memory,
        })
    }

    /// Open a linked driver with a graphics queue and core rendering commands.
    /// The caller supplies the driver and handles presentation separately.
    pub fn headless(entry: ash::Entry) -> Result<Gpu> {
        let app = vk::ApplicationInfo::default().application_name(c"theseus").api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: create infos borrow live data, and the entry outlives the device.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(vkerr("vkCreateInstance"))?;
        let open = || {
            // SAFETY: a live instance and physical devices enumerated from it.
            let physical = unsafe { instance.enumerate_physical_devices() }
                .map_err(vkerr("vkEnumeratePhysicalDevices"))?
                .into_iter()
                .next()
                .ok_or("no Vulkan device")?;
            let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no Vulkan graphics queue")? as u32;
            let props = unsafe { instance.get_physical_device_properties(physical) };
            let features = unsafe { instance.get_physical_device_features(physical) };
            let name = props.device_name_as_c_str().map_err(|e| e.to_string())?.to_string_lossy().into_owned();
            let dext = unsafe { instance.enumerate_device_extension_properties(physical) }
                .map_err(vkerr("vkEnumerateDeviceExtensionProperties"))?;
            let host_ext =
                dext.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ext::external_memory_host::NAME));
            let mut custom_border_color =
                dext.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ext::custom_border_color::NAME));
            if custom_border_color && props.api_version >= vk::API_VERSION_1_1 {
                let features2_entry = unsafe {
                    entry.get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceFeatures2".as_ptr())
                };
                custom_border_color = if features2_entry.is_some() {
                    let mut cb = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
                    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut cb);
                    // SAFETY: the Vulkan 1.1 core query entrypoint and query chain are available.
                    unsafe { instance.get_physical_device_features2(physical, &mut features2) };
                    custom_border_color_supported(
                        true,
                        true,
                        cb.custom_border_colors != 0,
                        cb.custom_border_color_without_format != 0,
                    )
                } else {
                    false
                };
            } else {
                custom_border_color = false;
            }
            let mut dext_names: Vec<*const c_char> = Vec::new();
            if host_ext {
                dext_names.push(ext::external_memory_host::NAME.as_ptr());
            }
            if custom_border_color {
                dext_names.push(ext::custom_border_color::NAME.as_ptr());
            }
            let q = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
            let mut cbf = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
                .custom_border_colors(custom_border_color)
                .custom_border_color_without_format(custom_border_color);
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .enabled_features(&features)
                .enabled_extension_names(&dext_names);
            if custom_border_color {
                info = info.push_next(&mut cbf);
            }
            // SAFETY: the selected family supports graphics and the queried features.
            let device = unsafe { instance.create_device(physical, &info, None) }.map_err(vkerr("vkCreateDevice"))?;
            let host_memory = host_ext.then(|| {
                let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
                // SAFETY: valid physical device and property chain.
                unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
                (
                    ext::external_memory_host::Device::new(&instance, &device),
                    if hp.min_imported_host_pointer_alignment != 0 {
                        hp.min_imported_host_pointer_alignment
                    } else {
                        4096
                    },
                )
            });
            Ok::<_, String>((
                physical,
                family,
                features,
                name,
                props.limits.max_sampler_anisotropy,
                device,
                host_memory,
                custom_border_color,
            ))
        };
        let (physical, family, features, name, max_anisotropy, device, host_memory, custom_border_color) = open()
            .inspect_err(|_| {
                // SAFETY: no device was created.
                unsafe { instance.destroy_instance(None) };
            })?;
        // SAFETY: device creation requested this queue.
        let queue = Mutex::new(unsafe { device.get_device_queue(family, 0) });
        Ok(Gpu {
            _entry: entry,
            instance,
            physical,
            device,
            queue,
            family,
            name,
            features,
            max_anisotropy,
            surface_fn: None,
            swapchain: false,
            mirror_clamp_to_edge: false,
            custom_border_color,
            host_memory,
        })
    }

    /// The instance's raw handle, for making a window's surface on it.
    pub fn raw_instance(&self) -> u64 {
        use ash::vk::Handle;
        self.instance.handle().as_raw()
    }

    /// Submits work to the queue, which threads share.
    pub fn submit(&self, submits: &[vk::SubmitInfo], fence: vk::Fence) -> Result<()> {
        // SAFETY: the queue is used under its lock; the caller's submit infos are valid.
        self.with_queue(|q| unsafe { self.device.queue_submit(q, submits, fence) }).map_err(vkerr("vkQueueSubmit"))
    }

    /// Presents a swapchain image on the graphics queue.
    pub fn present(&self, swapchain: &khr::swapchain::Device, info: &vk::PresentInfoKHR) -> Result<bool> {
        // SAFETY: the queue is used under its lock; the caller's present info is valid.
        self.with_queue(|q| unsafe { swapchain.queue_present(q, info) }).map_err(vkerr("vkQueuePresentKHR"))
    }

    /// Runs `f` with the queue locked.
    fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        f(*self.queue.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A memory type index with the given properties among `bits`.
    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Result<u32> {
        // SAFETY: valid physical device.
        let mp = unsafe { self.instance.get_physical_device_memory_properties(self.physical) };
        (0..mp.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want))
            .ok_or_else(|| format!("no Vulkan memory type {want:?}"))
    }

    /// The features `format` has with optimal tiling.
    pub fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        // SAFETY: valid physical device.
        unsafe { self.instance.get_physical_device_format_properties(self.physical, format) }.optimal_tiling_features
    }

    fn allocate(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory> {
        let ty = self.memory_type(req.memory_type_bits, want)?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        ALLOCATIONS.fetch_add(1, Relaxed);
        ALLOCATED_BYTES.fetch_add(req.size, Relaxed);
        // SAFETY: valid device and allocate info.
        unsafe { self.device.allocate_memory(&info, None) }.map_err(vkerr("vkAllocateMemory"))
    }
}

#[cfg(test)]
mod tests {
    use super::custom_border_color_supported;

    #[test]
    fn custom_border_color_requires_extension_query_and_both_features() {
        assert!(custom_border_color_supported(true, true, true, true));
        assert!(!custom_border_color_supported(false, true, true, true));
        assert!(!custom_border_color_supported(true, false, true, true));
        assert!(!custom_border_color_supported(true, true, false, true));
        assert!(!custom_border_color_supported(true, true, true, false));
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything made on the device holds an Arc to it, so is gone.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A buffer in host-visible, coherent memory, mapped for its whole life.
pub struct Buffer {
    gpu: Arc<Gpu>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    pub size: u64,
}

// The mapping is the buffer's own; users synchronise with the GPU themselves.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn new(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer> {
        Self::with(gpu, size, usage, vk::MemoryPropertyFlags::empty())
    }

    /// A buffer the CPU reads what the GPU wrote: in cached memory if there is any (uncached
    /// reads are slow).
    pub fn readback(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer> {
        Self::with(gpu, size, usage, vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|_| Self::with(gpu, size, usage, vk::MemoryPropertyFlags::empty()))
    }

    fn with(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags, extra: vk::MemoryPropertyFlags) -> Result<Buffer> {
        let d = &gpu.device;
        // SAFETY: valid device and create infos; the memory is bound once and mapped whole.
        unsafe {
            let buffer = d
                .create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(usage), None)
                .map_err(vkerr("vkCreateBuffer"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let memory = gpu
                .allocate(req, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | extra)
                .inspect_err(|_| d.destroy_buffer(buffer, None))?;
            let mut b = Buffer { gpu: gpu.clone(), buffer, memory, ptr: std::ptr::null_mut(), size };
            d.bind_buffer_memory(buffer, memory, 0).map_err(vkerr("vkBindBufferMemory"))?;
            b.ptr = d
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(vkerr("vkMapMemory"))? as *mut u8;
            Ok(b)
        }
    }

    /// The mapped bytes. The GPU must not be using them.
    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `size` mapped bytes, owned by this buffer.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the owner made sure the GPU is done with it.
        unsafe {
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// Host memory the GPU reads and writes in place (VK_EXT_external_memory_host): a buffer over
/// memory the program owns, which must stay mapped, and not be replaced, while the buffer lives.
pub struct HostBuffer {
    gpu: Arc<Gpu>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

// The memory is the program's; users synchronise with the GPU themselves.
unsafe impl Send for HostBuffer {}

impl HostBuffer {
    /// The alignment of what can be imported, if the device imports host memory at all.
    pub fn alignment(gpu: &Gpu) -> Option<u64> {
        gpu.host_memory.as_ref().map(|h| h.1)
    }

    /// A buffer over the `size` bytes at `ptr`, both aligned to [`Self::alignment`].
    ///
    /// # Safety
    /// The memory must stay mapped, and not be replaced, until the buffer is dropped and the GPU
    /// is done with it.
    pub unsafe fn import(gpu: &Arc<Gpu>, ptr: *mut u8, size: u64, usage: vk::BufferUsageFlags) -> Result<HostBuffer> {
        let Some((host, align)) = &gpu.host_memory else {
            return Err("the device cannot import host memory".into());
        };
        if !(ptr as u64 | size).is_multiple_of(*align) || size == 0 {
            return Err(format!("host memory at {ptr:?} ({size:#x} bytes) is not aligned to {align:#x}"));
        }
        let ty = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let d = &gpu.device;
        // SAFETY: the caller's memory; valid device and create infos.
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            (host.fp().get_memory_host_pointer_properties_ext)(d.handle(), ty, ptr.cast(), &mut props)
                .result()
                .map_err(vkerr("vkGetMemoryHostPointerPropertiesEXT"))?;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ty);
            let buffer = d
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).push_next(&mut external), None)
                .map_err(vkerr("vkCreateBuffer"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & props.memory_type_bits;
            let memory = gpu.memory_type(bits, vk::MemoryPropertyFlags::empty()).and_then(|t| {
                let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ty).host_pointer(ptr.cast());
                let info =
                    vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(t).push_next(&mut import);
                d.allocate_memory(&info, None).map_err(vkerr("vkAllocateMemory (host memory)"))
            });
            let memory = memory.inspect_err(|_| d.destroy_buffer(buffer, None))?;
            if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return Err(vkerr("vkBindBufferMemory")(e));
            }
            Ok(HostBuffer { gpu: gpu.clone(), buffer, memory })
        }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: the owner made sure the GPU is done with it.
        unsafe {
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// What an [`Image`] is made as.
#[derive(Clone, Copy, Debug)]
pub struct ImageInfo {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    /// Slices: more than one makes a 3D image (of one layer).
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub usage: vk::ImageUsageFlags,
    /// MUTABLE_FORMAT, CUBE_COMPATIBLE, ...
    pub flags: vk::ImageCreateFlags,
}

/// A view of part of an [`Image`]: type, format, swizzle, aspect, first level and count, first
/// layer and count.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct View {
    pub ty: vk::ImageViewType,
    pub format: vk::Format,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub aspect: vk::ImageAspectFlags,
    pub levels: (u32, u32),
    pub layers: (u32, u32),
}

/// A 2D image (with levels and layers) in device-local memory, with a view of its first level
/// and layer, and other views made on demand.
pub struct Image {
    gpu: Arc<Gpu>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub layers: u32,
    /// Bytes of device memory it holds.
    pub bytes: u64,
    views: Vec<(View, vk::ImageView)>,
}

impl Image {
    /// A 2D image of one level and layer.
    pub fn new(
        gpu: &Arc<Gpu>,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        let flags = vk::ImageCreateFlags::empty();
        Image::with(gpu, &ImageInfo { format, aspect, width, height, depth: 1, levels: 1, layers: 1, usage, flags })
    }

    pub fn with(gpu: &Arc<Gpu>, i: &ImageInfo) -> Result<Image> {
        let d = &gpu.device;
        // SAFETY: valid device and create infos.
        unsafe {
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .flags(i.flags)
                        .image_type(if i.depth > 1 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
                        .format(i.format)
                        .extent(vk::Extent3D { width: i.width, height: i.height, depth: i.depth.max(1) })
                        .mip_levels(i.levels)
                        .array_layers(i.layers)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(i.usage),
                    None,
                )
                .map_err(vkerr("vkCreateImage"))?;
            let req = d.get_image_memory_requirements(image);
            let memory = gpu
                .allocate(req, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .inspect_err(|_| d.destroy_image(image, None))?;
            let mut img = Image {
                gpu: gpu.clone(),
                image,
                view: vk::ImageView::null(),
                memory,
                format: i.format,
                aspect: i.aspect,
                width: i.width,
                height: i.height,
                levels: i.levels,
                layers: i.layers,
                bytes: req.size,
                views: vec![],
            };
            d.bind_image_memory(image, memory, 0).map_err(vkerr("vkBindImageMemory"))?;
            img.view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(if i.depth > 1 { vk::ImageViewType::TYPE_3D } else { vk::ImageViewType::TYPE_2D })
                        .format(i.format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default().aspect_mask(i.aspect).level_count(1).layer_count(1),
                        ),
                    None,
                )
                .map_err(vkerr("vkCreateImageView"))?;
            Ok(img)
        }
    }

    /// All of the image.
    pub fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default().aspect_mask(self.aspect).level_count(self.levels).layer_count(self.layers)
    }

    /// The view `v`, made if it was not; it lives as long as the image.
    pub fn view_of(&mut self, v: &View) -> Result<vk::ImageView> {
        if let Some(&(_, view)) = self.views.iter().find(|(k, _)| k == v) {
            return Ok(view);
        }
        let [r, g, b, a] = v.swizzle;
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(v.ty)
            .format(v.format)
            .components(vk::ComponentMapping { r, g, b, a })
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(v.aspect)
                    .base_mip_level(v.levels.0)
                    .level_count(v.levels.1)
                    .base_array_layer(v.layers.0)
                    .layer_count(v.layers.1),
            );
        // SAFETY: valid device and image.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }.map_err(vkerr("vkCreateImageView"))?;
        self.views.push((*v, view));
        Ok(view)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: the owner made sure the GPU is done with it; a null view is ignored.
        unsafe {
            for &(_, v) in &self.views {
                self.gpu.device.destroy_image_view(v, None);
            }
            self.gpu.device.destroy_image_view(self.view, None);
            self.gpu.device.destroy_image(self.image, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}
