//! The Rust half of a switch1 program's runtime: everything in crates/rt, and the display.
//!
//! vi's display thread (runtime/srv_vi.c) hands each frame it puts on screen to
//! [`switch1_display_frame`] and calls [`switch1_display_poll`] on the ticks between. The first
//! call opens a window; the thread that makes it is the only one that touches it. The Vulkan
//! device ([`host_gpu`]) is opened once, by the window or by the GPU's first rendering, and
//! shared. A gamepad, or else the keyboard, is player 1's controller ([`switch1_input`]).
//!
//! `THESEUS_HEADLESS=1` opens no window. `THESEUS_SCREENSHOT=<dir>` writes each second's frame to
//! `<dir>/frame-<second>.png` when it differs from the second before's. Frames the GPU rendered
//! are shown from its images; only a screenshot reads one back. With it set, F9 writes the next
//! 40 frames as `<dir>/burst-<n>.png`; with `THESEUS_DUMP_DRAWS` set, F10 writes out the draws of
//! the next frame.

extern crate theseus_rt;

use std::ffi::{CString, c_char};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use switch1_gpu::surface;

mod audio;
mod gpu;
mod host;
mod perf;
mod pipeline;
mod png;
mod render;
mod replay;
mod textures;

unsafe extern "C" {
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: display: %s".as_ptr(), m.as_ptr()) }
}

/// The host's Vulkan device.
fn host_gpu() -> Arc<vulkan::Gpu> {
    static GPU: OnceLock<Arc<vulkan::Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let g = vulkan::Gpu::new().unwrap_or_else(|e| fatal(e));
        eprintln!("theseus: switch1: rendering on {}", g.name);
        Arc::new(g)
    })
    .clone()
}

struct Screen {
    window: sdl::Window,
    presenter: vulkan::Presenter,
    size: (u32, u32),
}

struct Display {
    screen: Option<Screen>,
    pixels: Vec<u8>,
    shots: Option<PathBuf>,
    started: Instant,
    last_shot: Option<(u64, u64)>, // second, frame hash
}

static DISPLAY: Mutex<Option<Display>> = Mutex::new(None);

fn display() -> std::sync::MutexGuard<'static, Option<Display>> {
    let mut d = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    if d.is_none() {
        let headless = std::env::var_os("THESEUS_HEADLESS").is_some_and(|v| v != "0" && !v.is_empty());
        let screen = (!headless).then(|| open_screen().unwrap_or_else(|e| fatal(e)));
        let shots = std::env::var_os("THESEUS_SCREENSHOT").map(PathBuf::from);
        if let Some(s) = &shots {
            std::fs::create_dir_all(s).unwrap_or_else(|e| fatal(format!("{}: {e}", s.display())));
        }
        *d = Some(Display { screen, pixels: Vec::new(), shots, started: Instant::now(), last_shot: None });
    }
    d
}

fn open_screen() -> Result<Screen, String> {
    let window = sdl::Window::new("theseus", 1280, 720)?;
    let gpu = host_gpu();
    let surface = window.vulkan_surface(gpu.raw_instance())?;
    let size = window.size();
    let presenter = vulkan::Presenter::new(gpu, surface, size.0, size.1)?;
    REFRESH_MHZ.store((window.refresh_hz() * 1000.0) as u32, Ordering::Relaxed);
    Ok(Screen { window, presenter, size })
}

/// The refresh rate of the window's display in mHz; 0 before the window opens or without one.
static REFRESH_MHZ: AtomicU32 = AtomicU32::new(0);

/// The window display's refresh rate in mHz, for vi's tick (0: unknown or no window).
#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_refresh_mhz() -> u32 {
    REFRESH_MHZ.load(Ordering::Relaxed)
}

/// Player 1's buttons from the keyboard (NpadButton bits) and the left stick.
static KEYS: AtomicU64 = AtomicU64::new(0);

/// F9 with `THESEUS_SCREENSHOT` set: the next frames to write as `burst-<n>.png`, one per frame.
static BURST: AtomicU32 = AtomicU32::new(0);
static BURST_N: AtomicU32 = AtomicU32::new(0);
const BURST_FRAMES: u32 = 40;
const KEY_F9: u32 = 66;
/// F10 with `THESEUS_DUMP_DRAWS` set: the draws of the next whole frame are written out too.
static DUMP_ARM: AtomicBool = AtomicBool::new(false);
pub(crate) static DUMP_ON: AtomicBool = AtomicBool::new(false);
const KEY_F10: u32 = 67;

/// The gamepad that drives player 1 (the first connected; `NO_PAD` when none), the connected ones
/// in order, and its NpadButton bits, axes (left x, y, right x, y: SDL's, y down; then the left and
/// right triggers) and the digital state of the triggers.
const NO_PAD: u32 = u32::MAX;
static PAD: AtomicU32 = AtomicU32::new(NO_PAD);
static PADS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static PAD_BUTTONS: AtomicU64 = AtomicU64::new(0);
static PAD_AXES: [AtomicI32; 6] = [const { AtomicI32::new(0) }; 6];
/// A trigger counts as pressed (ZL, ZR) past this deflection (of 32767).
const TRIGGER_PRESS: i32 = 8000;
/// The left and right stick's radial dead zone (of 32767): drift below it reads as centered.
const STICK_DEAD_ZONE: f64 = 0.12 * 32767.0;

/// The NpadButton bit for an SDL_GamepadButton, by position (the bottom button is B, as on the
/// Pro Controller whatever its label), or the d-pad and sticks' clicks.
fn pad_bit(button: u8) -> Option<u32> {
    Some(match button {
        0 => 1,   // south: B
        1 => 0,   // east: A
        2 => 3,   // west: Y
        3 => 2,   // north: X
        4 => 11,  // back: Minus
        6 => 10,  // start: Plus
        7 => 4,   // left stick click
        8 => 5,   // right stick click
        9 => 6,   // left shoulder: L
        10 => 7,  // right shoulder: R
        11 => 13, // d-pad up
        12 => 15, // d-pad down
        13 => 12, // d-pad left
        14 => 14, // d-pad right
        _ => return None,
    })
}

/// Makes a gamepad's state player 1's, or clears it when none is left.
fn pad_select(pads: &[u32]) {
    PAD.store(pads.first().copied().unwrap_or(NO_PAD), Ordering::Relaxed);
    PAD_BUTTONS.store(0, Ordering::Relaxed);
    for a in &PAD_AXES {
        a.store(0, Ordering::Relaxed);
    }
}

/// The NpadButton bit for an SDL scancode, or the arrow keys' stick directions as 16..20.
fn key_bit(scancode: u32) -> Option<u32> {
    Some(match scancode {
        27 => 0,  // X: A
        29 => 1,  // Z: B
        22 => 2,  // S: X
        4 => 3,   // A: Y
        20 => 6,  // Q: L
        26 => 7,  // W: R
        30 => 8,  // 1: ZL
        31 => 9,  // 2: ZR
        40 => 10, // Return: Plus
        42 => 11, // Backspace: Minus
        13 => 12, // J: d-pad left
        12 => 13, // I: d-pad up
        15 => 14, // L: d-pad right
        14 => 15, // K: d-pad down
        80 => 16, // arrows: left stick left, up, right, down
        82 => 17,
        79 => 18,
        81 => 19,
        _ => return None,
    })
}

fn pump(screen: &mut Screen) {
    for e in screen.window.events() {
        match e {
            sdl::Event::Quit => {
                eprintln!("theseus: switch1: quitting (the window was closed, or the program was interrupted)");
                std::process::exit(0);
            }
            sdl::Event::PadAdded { pad } => {
                let mut pads = PADS.lock().unwrap();
                pads.push(pad);
                if PAD.load(Ordering::Relaxed) == NO_PAD {
                    pad_select(&pads);
                }
            }
            sdl::Event::PadRemoved { pad } => {
                let mut pads = PADS.lock().unwrap();
                pads.retain(|&p| p != pad);
                if PAD.load(Ordering::Relaxed) == pad {
                    pad_select(&pads);
                }
            }
            sdl::Event::PadButton { pad, button, down } if pad == PAD.load(Ordering::Relaxed) => {
                if let Some(b) = pad_bit(button) {
                    if down {
                        PAD_BUTTONS.fetch_or(1 << b, Ordering::Relaxed);
                    } else {
                        PAD_BUTTONS.fetch_and(!(1 << b), Ordering::Relaxed);
                    }
                }
            }
            sdl::Event::PadAxis { pad, axis, value } if pad == PAD.load(Ordering::Relaxed) => {
                if let Some(a) = PAD_AXES.get(axis as usize) {
                    a.store(value as i32, Ordering::Relaxed);
                }
                if axis == 4 || axis == 5 {
                    // ZL and ZR are buttons on the Pro Controller: the triggers' travel is digital.
                    let bit = 1u64 << (axis as u32 + 4);
                    if value as i32 > TRIGGER_PRESS {
                        PAD_BUTTONS.fetch_or(bit, Ordering::Relaxed);
                    } else {
                        PAD_BUTTONS.fetch_and(!bit, Ordering::Relaxed);
                    }
                }
            }
            sdl::Event::PadButton { .. } | sdl::Event::PadAxis { .. } => {}
            sdl::Event::Key { scancode, down } => {
                if scancode == KEY_F9 && down {
                    BURST.store(BURST_FRAMES, Ordering::Relaxed);
                }
                if scancode == KEY_F10 && down {
                    DUMP_ARM.store(true, Ordering::Relaxed);
                }
                if let Some(b) = key_bit(scancode) {
                    if down {
                        KEYS.fetch_or(1 << b, Ordering::Relaxed);
                    } else {
                        KEYS.fetch_and(!(1 << b), Ordering::Relaxed);
                    }
                }
            }
        }
    }
    let size = screen.window.size();
    if size != screen.size {
        screen.size = size;
        screen.presenter.resized();
    }
}

/// Polls the window's events.
#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_poll() {
    if let Some(s) = display().as_mut().and_then(|d| d.screen.as_mut()) {
        pump(s);
    }
}

/// Player 1's buttons from the gamepad and the keyboard; `sticks` gets the left stick's x and y,
/// then the right's (up positive, full deflection 0x7fff). A gamepad's stick wins over the
/// keyboard's arrow keys, which stand in for the left stick.
///
/// # Safety
/// `sticks` points to four writable i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_input(sticks: *mut i32) -> u64 {
    let k = KEYS.load(Ordering::Relaxed);
    let axis = |neg: u32, pos: u32| ((k >> pos & 1) as i32 - (k >> neg & 1) as i32) * 0x7fff;
    let pad = |x: usize, y: usize| {
        let (x, y) = (PAD_AXES[x].load(Ordering::Relaxed) as f64, PAD_AXES[y].load(Ordering::Relaxed) as f64);
        if x.hypot(y) < STICK_DEAD_ZONE { (0, 0) } else { (x.min(32767.0) as i32, (-y).min(32767.0) as i32) }
    };
    let (lx, ly) = match pad(0, 1) {
        (0, 0) => (axis(16, 18), axis(19, 17)),
        p => p,
    };
    let (rx, ry) = pad(2, 3);
    // SAFETY: the caller's four i32.
    unsafe {
        *sticks = lx;
        *sticks.add(1) = ly;
        *sticks.add(2) = rx;
        *sticks.add(3) = ry;
    }
    k | PAD_BUTTONS.load(Ordering::Relaxed)
}

const LAYOUT_PITCH: u32 = 1;
const LAYOUT_BLOCK_LINEAR: u32 = 3;
const FORMAT_A8B8G8R8: u64 = 0x1_0053_2120;

/// Shows one frame: the `crop` (left, top, right, bottom; all zero for the whole surface) of
/// `size` bytes of guest memory at `mem` holding a `width` x `height` surface with rows of `pitch`
/// bytes, laid out as `layout` (an NvGraphicBuffer's layout field). `transform` is the buffer
/// transform the title queued it with: 0, or 2 to show it upside down.
///
/// # Safety
/// `mem` points to `size` readable bytes, `crop` to four i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_display_frame(
    mem: *const u8,
    size: u64,
    width: u32,
    height: u32,
    pitch: u32,
    layout: u32,
    block_height_log2: u32,
    format: u64,
    crop: *const i32,
    transform: u32,
) {
    if !matches!(transform, 0 | 2) {
        fatal(format!("a frame queued with buffer transform {transform:#x} is not supported"));
    }
    let flip_v = transform == 2;
    if std::env::var_os("THESEUS_TRACE_PRESENT").is_some() {
        eprintln!("[present] {:#x} {width}x{height} pitch {pitch} layout {layout} crop {:?}", mem as usize, unsafe {
            std::slice::from_raw_parts(crop, 4)
        });
    }
    if format != FORMAT_A8B8G8R8 {
        fatal(format!("frames in color format {format:#x} are not supported"));
    }
    // SAFETY: the caller's four i32.
    let crop = unsafe { std::slice::from_raw_parts(crop, 4) };
    let (x, y, cw, ch) = match crop {
        [0, 0, 0, 0] => (0, 0, width as usize, height as usize),
        &[l, t, r, b] if 0 <= l && l < r && r as u32 <= width && 0 <= t && t < b && b as u32 <= height => {
            (l as usize, t as usize, (r - l) as usize, (b - t) as usize)
        }
        _ => fatal(format!("a frame cropped to {crop:?} of {width}x{height}")),
    };
    let (h, row) = (height as usize, width as usize * 4);
    let need = match layout {
        LAYOUT_PITCH => pitch as usize * (h - 1) + row,
        LAYOUT_BLOCK_LINEAR => surface::block_linear_size(pitch as usize, h, block_height_log2),
        _ => fatal(format!("frames in layout {layout} are not supported")),
    };
    if (pitch as usize) < row || need as u64 > size {
        fatal(format!("a {width}x{height} frame of pitch {pitch} does not fit its {size:#x} bytes"));
    }
    // The draws of the frame after F10 are dumped: on from this frame's end, off at the next.
    let was_on = DUMP_ON.swap(false, Ordering::Relaxed);
    if was_on {
        eprintln!("theseus: switch1: draw dump done; the window is responsive again");
    } else if DUMP_ARM.swap(false, Ordering::Relaxed) {
        eprintln!("theseus: switch1: dumping the next frame's draws; the window freezes until it is done");
        DUMP_ON.store(true, Ordering::Relaxed);
    }
    perf::frame();
    let mut guard = display();
    let d = guard.as_mut().unwrap();
    // A frame the GPU rendered is shown from its image, without reading it back, unless a
    // screenshot is due; without a window and a screenshot nothing is done.
    let second = d.started.elapsed().as_secs();
    let burst = d.shots.is_some() && BURST.load(Ordering::Relaxed) > 0;
    let shot = d.shots.is_some() && (burst || d.last_shot.is_none_or(|(s, _)| s != second));
    if !shot {
        let Some(s) = d.screen.as_mut() else { return };
        let area = [x as u32, y as u32, cw as u32, ch as u32];
        let shown = gpu::with_frame(mem as usize, area, |image| {
            pump(s);
            let size = s.size;
            s.presenter.present_image(image, (area[0], area[1]), area[2], area[3], size, flip_v)
        });
        if let Some(r) = shown {
            return r.unwrap_or_else(|e| fatal(e));
        }
    }
    gpu::flush(mem as usize, need);
    // SAFETY: the caller's memory, `size` >= `need` bytes.
    let src = unsafe { std::slice::from_raw_parts(mem, need) };
    let wide;
    let rows = match layout {
        LAYOUT_PITCH => src,
        _ => {
            let mut w = vec![0u8; pitch as usize * h];
            surface::deswizzle(src, pitch as usize, h, block_height_log2, &mut w);
            wide = w;
            &wide[..]
        }
    };
    let out = cw * 4;
    d.pixels.resize(out * ch, 0);
    for (i, line) in d.pixels.chunks_exact_mut(out).enumerate() {
        let from = if flip_v { ch - 1 - i } else { i };
        line.copy_from_slice(&rows[(y + from) * pitch as usize + x * 4..][..out]);
    }
    let (width, height) = (cw as u32, ch as u32);
    if let Some(dir) = &d.shots {
        let hash = fnv(&d.pixels);
        if burst {
            BURST.fetch_sub(1, Ordering::Relaxed);
            let n = BURST_N.fetch_add(1, Ordering::Relaxed);
            let p = dir.join(format!("burst-{n:05}.png"));
            std::fs::write(&p, png::encode(&d.pixels, width, height))
                .unwrap_or_else(|e| fatal(format!("{}: {e}", p.display())));
        } else if d.last_shot.is_none_or(|(s, h)| s != second && h != hash) {
            let p = dir.join(format!("frame-{second:05}.png"));
            std::fs::write(&p, png::encode(&d.pixels, width, height))
                .unwrap_or_else(|e| fatal(format!("{}: {e}", p.display())));
        }
        d.last_shot = Some((second, hash));
    }
    if let Some(s) = d.screen.as_mut() {
        pump(s);
        let size = s.size;
        // The rows are already flipped above.
        s.presenter.present(&d.pixels, width, height, size, false).unwrap_or_else(|e| fatal(e));
    }
}

fn fnv(b: &[u8]) -> u64 {
    b.chunks(8).fold(0xcbf2_9ce4_8422_2325, |h, c| {
        let mut v = [0u8; 8];
        v[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(v)).wrapping_mul(0x100_0000_01b3)
    })
}
