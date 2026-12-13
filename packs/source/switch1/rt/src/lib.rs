//! The Rust half of a switch1 program's runtime: everything in crates/rt, the GPU's command
//! processor ([`gpu`]), and with the `host` feature the display, input and audio ([`display`],
//! [`audio`]) and rendering on the host's GPU ([`render`]). Without it, [`portable`] provides the device interface for
//! them.

// Without a host GPU, much of what the command processor gathers for the renderer is not read.
#![cfg_attr(not(feature = "host"), allow(dead_code))]

extern crate theseus_rt;

use std::ffi::{CString, c_char};

mod frame;
mod gpu;
mod ops;
mod replay;

#[cfg(feature = "host")]
mod audio;
#[cfg(feature = "host")]
mod display;
#[cfg(feature = "host")]
mod host;
#[cfg(feature = "host")]
mod perf;
#[cfg(feature = "host")]
mod pipeline;
#[cfg(feature = "host")]
mod png;
#[cfg(feature = "host")]
mod render;
#[cfg(feature = "host")]
mod textures;
#[cfg(feature = "host")]
use display::{DUMP_ON, host_gpu};

#[cfg(not(feature = "host"))]
mod portable;
#[cfg(not(feature = "host"))]
mod shader_cache;
#[cfg(not(feature = "host"))]
use portable::render;

unsafe extern "C" {
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: display: %s".as_ptr(), m.as_ptr()) }
}
