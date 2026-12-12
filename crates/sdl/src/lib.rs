//! A window for a built program's display, through SDL3: created with a Vulkan surface, its
//! events pumped from the thread that created it; and audio output streams. Only the few SDL
//! functions in use are declared here; the program is linked with the system's libSDL3.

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

const SDL_INIT_AUDIO: u32 = 0x10;
const SDL_INIT_VIDEO: u32 = 0x20;
const SDL_INIT_GAMEPAD: u32 = 0x2000;
const SDL_AUDIO_S16: u32 = 0x8010;
const SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK: u32 = 0xffff_ffff;
const SDL_WINDOW_RESIZABLE: u64 = 0x20;
const SDL_WINDOW_VULKAN: u64 = 0x1000_0000;
const SDL_EVENT_QUIT: u32 = 0x100;
const SDL_EVENT_WINDOW_CLOSE_REQUESTED: u32 = 0x210;
const SDL_EVENT_KEY_DOWN: u32 = 0x300;
const SDL_EVENT_KEY_UP: u32 = 0x301;
const SDL_EVENT_GAMEPAD_AXIS_MOTION: u32 = 0x650;
const SDL_EVENT_GAMEPAD_BUTTON_DOWN: u32 = 0x651;
const SDL_EVENT_GAMEPAD_BUTTON_UP: u32 = 0x652;
const SDL_EVENT_GAMEPAD_ADDED: u32 = 0x653;
const SDL_EVENT_GAMEPAD_REMOVED: u32 = 0x654;

#[repr(C)]
struct SdlAudioSpec {
    format: u32,
    channels: c_int,
    freq: c_int,
}

#[repr(C)]
struct SdlAudioStream {
    _private: [u8; 0],
}

/// SDL_DisplayMode, up to the refresh rate.
#[repr(C)]
struct SdlDisplayMode {
    display: u32,
    format: u32,
    w: c_int,
    h: c_int,
    pixel_density: f32,
    refresh_rate: f32,
}

unsafe extern "C" {
    fn SDL_Init(flags: u32) -> bool;
    fn SDL_SetHint(name: *const c_char, value: *const c_char) -> bool;
    fn SDL_InitSubSystem(flags: u32) -> bool;
    fn SDL_OpenAudioDeviceStream(
        device: u32,
        spec: *const SdlAudioSpec,
        callback: *const c_void,
        userdata: *mut c_void,
    ) -> *mut SdlAudioStream;
    fn SDL_ResumeAudioStreamDevice(stream: *mut SdlAudioStream) -> bool;
    fn SDL_PutAudioStreamData(stream: *mut SdlAudioStream, buf: *const c_void, len: c_int) -> bool;
    fn SDL_GetAudioStreamQueued(stream: *mut SdlAudioStream) -> c_int;
    fn SDL_GetError() -> *const c_char;
    fn SDL_CreateWindow(title: *const c_char, w: c_int, h: c_int, flags: u64) -> *mut SdlWindow;
    fn SDL_Vulkan_CreateSurface(w: *mut SdlWindow, instance: *mut c_void, alloc: *const c_void, out: *mut u64) -> bool;
    fn SDL_GetDisplayForWindow(w: *mut SdlWindow) -> u32;
    fn SDL_GetCurrentDisplayMode(display: u32) -> *const SdlDisplayMode;
    fn SDL_GetWindowSizeInPixels(w: *mut SdlWindow, width: *mut c_int, height: *mut c_int) -> bool;
    fn SDL_PollEvent(e: *mut SdlEvent) -> bool;
    fn SDL_OpenGamepad(id: u32) -> *mut c_void;
    fn SDL_GetGamepadFromID(id: u32) -> *mut c_void;
    fn SDL_CloseGamepad(pad: *mut c_void);
    fn SDL_GetGamepadName(pad: *mut c_void) -> *const c_char;
}

fn error(what: &str) -> String {
    // SAFETY: SDL_GetError returns a valid C string owned by SDL.
    format!("{what}: {}", unsafe { CStr::from_ptr(SDL_GetError()) }.to_string_lossy())
}

/// A key's or a gamepad's state change: keys by SDL scancode, gamepads by instance id (`pad`),
/// SDL_GamepadButton and SDL_GamepadAxis (axes -32768 to 32767, triggers 0 to 32767).
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Quit,
    Key {
        scancode: u32,
        down: bool,
    },
    PadButton {
        pad: u32,
        button: u8,
        down: bool,
    },
    PadAxis {
        pad: u32,
        axis: u8,
        value: i16,
    },
    /// A gamepad was connected (and opened) or removed.
    PadAdded {
        pad: u32,
    },
    PadRemoved {
        pad: u32,
    },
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
            // A gamepad keeps working while the window is not focused (the game is played with
            // the terminal or another window in front, too).
            SDL_SetHint(c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS".as_ptr(), c"1".as_ptr());
            if !SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD) {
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

    /// Creates the window's surface on a Vulkan instance (raw handles).
    pub fn vulkan_surface(&self, instance: u64) -> Result<u64, String> {
        let mut s = 0u64;
        // SAFETY: the instance is live and has the window system's surface extension.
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

    /// The refresh rate of the display the window is on, in Hz; 0 when SDL does not know it.
    pub fn refresh_hz(&self) -> f32 {
        // SAFETY: valid window; SDL returns a mode it owns, or null.
        let mode = unsafe { SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(self.raw)) };
        if mode.is_null() { 0.0 } else { unsafe { (*mode).refresh_rate } }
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
                // SDL_GamepadButtonEvent and SDL_GamepadAxisEvent: the instance id at byte 16, the
                // button or axis at 20, then the button's state at 21 or the axis value at 24.
                SDL_EVENT_GAMEPAD_BUTTON_DOWN | SDL_EVENT_GAMEPAD_BUTTON_UP => v.push(Event::PadButton {
                    pad: u32::from_ne_bytes(e.rest[12..16].try_into().unwrap()),
                    button: e.rest[16],
                    down: e.kind == SDL_EVENT_GAMEPAD_BUTTON_DOWN,
                }),
                SDL_EVENT_GAMEPAD_AXIS_MOTION => v.push(Event::PadAxis {
                    pad: u32::from_ne_bytes(e.rest[12..16].try_into().unwrap()),
                    axis: e.rest[16],
                    value: i16::from_ne_bytes(e.rest[20..22].try_into().unwrap()),
                }),
                SDL_EVENT_GAMEPAD_ADDED => {
                    let pad = u32::from_ne_bytes(e.rest[12..16].try_into().unwrap());
                    // SAFETY: SDL opens the gamepad it just announced; its name is SDL's string.
                    let name = unsafe {
                        let g = SDL_OpenGamepad(pad);
                        if g.is_null() {
                            eprintln!("theseus: sdl: cannot open gamepad {pad}: {}", error("SDL_OpenGamepad"));
                            continue;
                        }
                        CStr::from_ptr(SDL_GetGamepadName(g)).to_string_lossy().into_owned()
                    };
                    eprintln!("theseus: sdl: gamepad {pad} connected: {name}");
                    v.push(Event::PadAdded { pad });
                }
                SDL_EVENT_GAMEPAD_REMOVED => {
                    let pad = u32::from_ne_bytes(e.rest[12..16].try_into().unwrap());
                    // SAFETY: closes the handle SDL_OpenGamepad returned, if there is one.
                    unsafe {
                        let g = SDL_GetGamepadFromID(pad);
                        if !g.is_null() {
                            SDL_CloseGamepad(g);
                        }
                    }
                    eprintln!("theseus: sdl: gamepad {pad} removed");
                    v.push(Event::PadRemoved { pad });
                }
                _ => {}
            }
        }
        v
    }
}

/// A playback stream of interleaved signed 16-bit samples on the default output device. SDL
/// mixes the streams of several of these, and converts to the device's rate and channel layout.
pub struct AudioOut {
    raw: *mut SdlAudioStream,
    frame_bytes: usize,
}

// SDL streams are thread safe.
unsafe impl Send for AudioOut {}
unsafe impl Sync for AudioOut {}

impl AudioOut {
    /// Opens a stream of `channels` channels at `rate` Hz, playing at once.
    pub fn new(rate: u32, channels: u32) -> Result<AudioOut, String> {
        let spec = SdlAudioSpec { format: SDL_AUDIO_S16, channels: channels as c_int, freq: rate as c_int };
        // SAFETY: plain SDL calls with valid arguments.
        unsafe {
            if !SDL_InitSubSystem(SDL_INIT_AUDIO) {
                return Err(error("SDL_InitSubSystem(audio)"));
            }
            let raw = SDL_OpenAudioDeviceStream(
                SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
                &spec,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if raw.is_null() {
                return Err(error("SDL_OpenAudioDeviceStream"));
            }
            if !SDL_ResumeAudioStreamDevice(raw) {
                return Err(error("SDL_ResumeAudioStreamDevice"));
            }
            Ok(AudioOut { raw, frame_bytes: 2 * channels as usize })
        }
    }

    /// Queues `samples` (whole frames of interleaved samples) for playing.
    pub fn put(&self, samples: &[i16]) -> Result<(), String> {
        debug_assert!((samples.len() * 2).is_multiple_of(self.frame_bytes));
        // SAFETY: the samples are readable for their length.
        if unsafe { SDL_PutAudioStreamData(self.raw, samples.as_ptr().cast(), (samples.len() * 2) as c_int) } {
            Ok(())
        } else {
            Err(error("SDL_PutAudioStreamData"))
        }
    }

    /// The frames queued and not yet taken by the device.
    pub fn queued(&self) -> u32 {
        // SAFETY: a live stream.
        let b = unsafe { SDL_GetAudioStreamQueued(self.raw) };
        (b.max(0) as usize / self.frame_bytes) as u32
    }
}
