//! Audio output for the runtime's audio services: streams of interleaved 16-bit samples on the
//! default output device, through SDL. With `THESEUS_HEADLESS=1` no device is opened.

use sdl::AudioOut;
use std::ffi::c_void;
use std::sync::OnceLock;

fn headless() -> bool {
    static H: OnceLock<bool> = OnceLock::new();
    *H.get_or_init(|| std::env::var_os("THESEUS_HEADLESS").is_some_and(|v| v != "0" && !v.is_empty()))
}

/// Opens an output stream, or returns null: headless, or no device (a message says which).
#[unsafe(no_mangle)]
pub extern "C" fn switch1_audio_open(rate: u32, channels: u32) -> *mut c_void {
    if headless() {
        return std::ptr::null_mut();
    }
    match AudioOut::new(rate, channels) {
        Ok(a) => Box::into_raw(Box::new(a)).cast(),
        Err(e) => {
            eprintln!("theseus: switch1: no audio output ({e}); audio is timed and not played");
            std::ptr::null_mut()
        }
    }
}

/// Queues `frames` frames of interleaved samples.
///
/// # Safety
/// `stream` came from `switch1_audio_open`; `samples` holds `frames` frames of the stream's
/// channel count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_put(stream: *mut c_void, samples: *const i16, frames: u32, channels: u32) {
    // SAFETY: the caller's stream and samples.
    let (a, s) = unsafe {
        (&*stream.cast::<AudioOut>(), std::slice::from_raw_parts(samples, frames as usize * channels as usize))
    };
    if let Err(e) = a.put(s) {
        eprintln!("theseus: switch1: audio: {e}");
    }
}

/// The frames queued in the stream and not yet taken by the device.
///
/// # Safety
/// `stream` came from `switch1_audio_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_queued(stream: *mut c_void) -> u32 {
    // SAFETY: the caller's stream.
    unsafe { &*stream.cast::<AudioOut>() }.queued()
}
