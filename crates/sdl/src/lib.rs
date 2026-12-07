//! A window for a built program's display, through SDL3: created with a Vulkan surface, its
//! events pumped from the thread that created it. Only the few SDL functions in use are declared
//! here; the program is linked with the system's libSDL3.

use std::ffi::{CStr, CString, c_char, c_int, c_void};

#[repr(C)]
struct SdlWindow {
    _private: [u8; 0],
}

/// SDL_Event: a 128-byte union whose first field is the event type.
#[repr(C, align(8))]
struct SdlEvent {
    kind: u32,
    rest: [u8; 124],
}

const SDL_INIT_VIDEO: u32 = 0x20;
const SDL_WINDOW_RESIZABLE: u64 = 0x20;
const SDL_WINDOW_VULKAN: u64 = 0x1000_0000;
const SDL_EVENT_QUIT: u32 = 0x100;
const SDL_EVENT_WINDOW_CLOSE_REQUESTED: u32 = 0x210;
const SDL_EVENT_KEY_DOWN: u32 = 0x300;
const SDL_EVENT_KEY_UP: u32 = 0x301;

unsafe extern "C" {
    fn SDL_Init(flags: u32) -> bool;
    fn SDL_GetError() -> *const c_char;
    fn SDL_CreateWindow(title: *const c_char, w: c_int, h: c_int, flags: u64) -> *mut SdlWindow;
    fn SDL_Vulkan_GetInstanceExtensions(count: *mut u32) -> *const *const c_char;
    fn SDL_Vulkan_CreateSurface(w: *mut SdlWindow, instance: *mut c_void, alloc: *const c_void, out: *mut u64) -> bool;
    fn SDL_GetWindowSizeInPixels(w: *mut SdlWindow, width: *mut c_int, height: *mut c_int) -> bool;
    fn SDL_PollEvent(e: *mut SdlEvent) -> bool;
}

fn error(what: &str) -> String {
    // SAFETY: SDL_GetError returns a valid C string owned by SDL.
    format!("{what}: {}", unsafe { CStr::from_ptr(SDL_GetError()) }.to_string_lossy())
}

/// A key's state change, by SDL scancode.
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Quit,
    Key { scancode: u32, down: bool },
}

pub struct Window {
    raw: *mut SdlWindow,
}

// The window is used from the thread that created it; the handle only moves with its owner.
unsafe impl Send for Window {}

impl Window {
    /// Opens a resizable window able to show Vulkan output.
    pub fn new(title: &str, width: u32, height: u32) -> Result<Window, String> {
        let t = CString::new(title).map_err(|e| e.to_string())?;
        // SAFETY: plain SDL calls with valid arguments.
        unsafe {
            if !SDL_Init(SDL_INIT_VIDEO) {
                return Err(error("SDL_Init"));
            }
            let raw =
                SDL_CreateWindow(t.as_ptr(), width as c_int, height as c_int, SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
            if raw.is_null() {
                return Err(error("SDL_CreateWindow"));
            }
            Ok(Window { raw })
        }
    }

    /// The Vulkan instance extensions a surface for this window needs.
    pub fn vulkan_extensions(&self) -> Result<Vec<*const c_char>, String> {
        let mut n = 0u32;
        // SAFETY: SDL returns an array of n static strings, or null.
        let p = unsafe { SDL_Vulkan_GetInstanceExtensions(&mut n) };
        if p.is_null() {
            return Err(error("SDL_Vulkan_GetInstanceExtensions"));
        }
        Ok((0..n as usize).map(|i| unsafe { *p.add(i) }).collect())
    }

    /// Creates the window's surface on a Vulkan instance (raw handles).
    pub fn vulkan_surface(&self, instance: u64) -> Result<u64, String> {
        let mut s = 0u64;
        // SAFETY: the instance is live and was created with vulkan_extensions().
        if !unsafe { SDL_Vulkan_CreateSurface(self.raw, instance as usize as *mut c_void, std::ptr::null(), &mut s) } {
            return Err(error("SDL_Vulkan_CreateSurface"));
        }
        Ok(s)
    }

    /// The drawable size in pixels.
    pub fn size(&self) -> (u32, u32) {
        let (mut w, mut h) = (0, 0);
        // SAFETY: valid window and out pointers.
        unsafe { SDL_GetWindowSizeInPixels(self.raw, &mut w, &mut h) };
        (w.max(0) as u32, h.max(0) as u32)
    }

    /// The events since the last call.
    pub fn events(&self) -> Vec<Event> {
        let mut v = Vec::new();
        let mut e = SdlEvent { kind: 0, rest: [0; 124] };
        // SAFETY: SDL fills the 128-byte event.
        while unsafe { SDL_PollEvent(&mut e) } {
            match e.kind {
                SDL_EVENT_QUIT | SDL_EVENT_WINDOW_CLOSE_REQUESTED => v.push(Event::Quit),
                SDL_EVENT_KEY_DOWN | SDL_EVENT_KEY_UP => {
                    // SDL_KeyboardEvent: scancode at byte 24, repeat at byte 37 (rest starts at 4).
                    let scancode = u32::from_ne_bytes(e.rest[20..24].try_into().unwrap());
                    if e.rest[33] == 0 {
                        v.push(Event::Key { scancode, down: e.kind == SDL_EVENT_KEY_DOWN });
                    }
                }
                _ => {}
            }
        }
        v
    }
}
