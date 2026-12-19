//! The Rust half of a switch1 runtime. The renderer uses a desktop or statically linked
//! Vulkan driver. Without the host feature, platform devices handle display, audio and input.

// Without a host GPU, much of what the command processor gathers for the renderer is not read.
#![cfg_attr(not(feature = "host"), allow(dead_code))]

extern crate theseus_rt;

use std::ffi::{CString, c_char};

mod frame;
mod gpu;
mod nvn_programs;
mod ops;
mod replay;

#[cfg(feature = "host")]
mod audio;
#[cfg(feature = "host")]
mod display;
#[cfg(feature = "renderer")]
mod host;
#[cfg(feature = "renderer")]
mod nvn_textures;
#[cfg(feature = "renderer")]
mod perf;
#[cfg(feature = "renderer")]
mod pipeline;
mod png;
#[cfg(feature = "renderer")]
mod render;
#[cfg(feature = "renderer")]
mod textures;
#[cfg(feature = "host")]
use display::{DUMP_ON, host_gpu};

#[cfg(not(feature = "host"))]
mod portable;
#[cfg(any(not(feature = "host"), feature = "renderer"))]
mod shader_cache;
#[cfg(not(feature = "renderer"))]
use portable::render;

#[cfg(all(feature = "renderer", not(feature = "host")))]
static DUMP_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(all(feature = "renderer", not(feature = "host")))]
fn host_gpu() -> std::sync::Arc<vulkan::Gpu> {
    unsafe extern "system" {
        fn vkGetInstanceProcAddr(instance: ash::vk::Instance, name: *const c_char) -> ash::vk::PFN_vkVoidFunction;
    }
    // SAFETY: the linked driver stays loaded for the life of the process.
    let entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: vkGetInstanceProcAddr }) };
    let gpu = vulkan::Gpu::headless(entry).unwrap_or_else(|e| fatal(e));
    eprintln!("theseus: switch1: rendering with {}", gpu.name);
    std::sync::Arc::new(gpu)
}

unsafe extern "C" {
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: display: %s".as_ptr(), m.as_ptr()) }
}
