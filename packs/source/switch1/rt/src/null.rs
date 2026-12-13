//! What stands in for the display, input, audio and the host GPU without the `host` feature: no
//! window, no buttons pressed, no audio device, and a renderer that does no rendering. Guest
//! memory is all there is, so what waits for the GPU's work completes at once and nothing needs
//! flushing. What draws, compute launches, clears and blits would write is not written
//! (docs/dev/debt.md).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

pub mod render {
    pub(crate) use crate::ops::{
        ColorClear, DepthClear, Dispatch, Done, Draw, Layout, Surface, color_format, read_words,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    pub struct Renderer;

    /// Says once that the GPU's work is skipped, naming the first kind seen.
    fn skipped(what: &str) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("theseus: switch1: no host GPU in this build; {what} and all other rendering are skipped");
        }
    }

    impl Renderer {
        pub fn later(&mut self, d: Done) -> Option<Done> {
            Some(d)
        }
        pub fn settle(&mut self, _host: usize, _size: usize) {}
        pub fn before_write(&mut self, _host: usize, _len: usize) {}
        pub fn written(&mut self, _host: usize, _len: usize) {}
        pub fn flush(&mut self, _host: usize, _size: usize) {}
        pub fn drain(&mut self) {}
        pub fn end_guest_submission(&mut self) {}
        pub fn clear_color(&mut self, _c: ColorClear) {
            skipped("a color clear")
        }
        pub fn clear_depth(&mut self, _c: DepthClear) {
            skipped("a depth clear")
        }
        pub fn blit(&mut self, _src: Surface, _dst: Surface, _from: [i32; 4], _to: [i32; 4], _linear: bool) {
            skipped("a 2D blit")
        }
        pub fn draw(&mut self, _d: &Draw) {
            skipped("a draw")
        }
        pub fn dispatch(&mut self, _d: &Dispatch) {
            skipped("a compute launch")
        }
    }
}

/// No display: 0, unknown refresh rate.
#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_refresh_mhz() -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_poll() {}

/// No controller: nothing pressed, sticks centered.
///
/// # Safety
/// `sticks` points to four writable i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_input(sticks: *mut i32) -> u64 {
    // SAFETY: the caller's four i32.
    unsafe { std::ptr::write_bytes(sticks, 0, 4) };
    0
}

/// A frame is not shown. Every 600th is counted on stderr, to show the program is running.
///
/// # Safety
/// None needed: nothing is read.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn switch1_display_frame(
    _mem: *const u8,
    _size: u64,
    width: u32,
    height: u32,
    _pitch: u32,
    _layout: u32,
    _block_height_log2: u32,
    _format: u64,
    _crop: *const i32,
    _transform: u32,
) {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    let n = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(600) {
        eprintln!("theseus: switch1: frame {n} ({width}x{height}), not shown");
    }
}

/// No audio device: the services time audio and do not play it.
#[unsafe(no_mangle)]
pub extern "C" fn switch1_audio_open(_rate: u32, _channels: u32) -> *mut c_void {
    std::ptr::null_mut()
}

/// Never called: there are no streams.
///
/// # Safety
/// None needed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_put(_stream: *mut c_void, _samples: *const i16, _frames: u32, _channels: u32) {
    crate::fatal("audio queued to a stream that was not opened".into())
}

/// Never called: there are no streams.
///
/// # Safety
/// None needed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_queued(_stream: *mut c_void) -> u32 {
    crate::fatal("audio queue read from a stream that was not opened".into())
}
