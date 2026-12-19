//! CPU rendering and display through the target devices, without the desktop libraries.
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(not(feature = "renderer"))]
pub mod render {
    pub(crate) use crate::ops::{
        ColorClear, DepthClear, Dispatch, Done, Draw, Layout, Surface, color_format, read_words,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    use switch1_gpu::blit::{self, Area};
    use switch1_gpu::shader::Stage;

    #[derive(Default)]
    pub struct Renderer {
        src: Vec<u8>,
        dst: Vec<u8>,
        shaders: crate::shader_cache::Cache,
    }

    fn rgba(s: Surface) -> bool {
        !s.depth && matches!(s.format, 0xd5 | 0xd6 | 0xf9 | 0xfa | 0xcf | 0xd0 | 0xe6 | 0xe7)
    }

    fn read(s: Surface, rows: &mut Vec<u8>) {
        let addr = crate::gpu::translate(s.va, s.size() as u64);
        rows.resize(s.width as usize * s.height as usize * 4, 0);
        // SAFETY: translate checked the entire mapping under the replay map lock.
        s.read(unsafe { std::slice::from_raw_parts(addr, s.size()) }, rows);
    }

    fn write(s: Surface, rows: &[u8]) {
        let addr = crate::gpu::translate(s.va, s.size() as u64);
        // SAFETY: replay holds the map lock and owns the destination until completion.
        s.write(rows, unsafe { std::slice::from_raw_parts_mut(addr, s.size()) });
    }

    /// Says once that the GPU's work is skipped, naming the first kind seen.
    fn skipped(what: &str) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("theseus: switch1: CPU renderer skipped {what}; shader draws, depth and compute are unavailable");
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
        pub fn clear_color(&mut self, c: ColorClear) {
            let t = c.target;
            if !super::available() || !rgba(t) {
                return skipped("a color clear");
            }
            let [x, y, w, h] = c.rect;
            if x > t.width || y > t.height || w > t.width - x || h > t.height - y {
                return skipped("an out-of-bounds clear");
            }
            let mut color = c.values.map(|v| (f32::from_bits(v).clamp(0., 1.) * 255.).round() as u8);
            if matches!(t.format, 0xd6 | 0xfa | 0xd0 | 0xe7) {
                for (o, v) in color[..3].iter_mut().zip(c.values) {
                    let f = f32::from_bits(v).clamp(0., 1.);
                    let encoded = if f <= 0.0031308 { 12.92 * f } else { 1.055 * f.powf(1. / 2.4) - 0.055 };
                    *o = (encoded * 255.).round() as u8;
                }
            }
            if matches!(t.format, 0xcf | 0xd0 | 0xe6 | 0xe7) {
                color.swap(0, 2)
            }
            if w == t.width && h == t.height {
                self.dst.resize(w as usize * h as usize * 4, 0);
            } else {
                read(t, &mut self.dst)
            }
            for row in y..y + h {
                let at = (row as usize * t.width as usize + x as usize) * 4;
                self.dst[at..at + w as usize * 4].as_chunks_mut::<4>().0.fill(color);
            }
            write(t, &self.dst);
        }
        pub fn clear_depth(&mut self, _c: DepthClear) {
            skipped("a depth clear")
        }
        pub fn blit(&mut self, src: Surface, dst: Surface, from: [i32; 4], to: [i32; 4], linear: bool) {
            if !super::available()
                || !rgba(src)
                || !rgba(dst)
                || color_format(src.format).unwrap().0 != color_format(dst.format).unwrap().0
            {
                return skipped("a 2D format conversion");
            }
            read(src, &mut self.src);
            let a = Area { width: src.width as usize, rect: from };
            let b = Area { width: dst.width as usize, rect: to };
            if to == [0, 0, dst.width as i32, dst.height as i32] {
                self.dst.resize(b.width * dst.height as usize * 4, 0);
            } else {
                read(dst, &mut self.dst)
            }
            if !blit::copy(&self.src, a, &mut self.dst, b, linear) {
                return skipped("a clipped blit");
            }
            write(dst, &self.dst);
        }
        /// Draws are not rendered yet; their programs are looked up in the compiled shader cache,
        /// so the PC can compile the ones it lacks.
        pub fn draw(&mut self, d: &Draw) {
            self.shaders.program(Stage::Vertex, d.vertex, &d.vertex_options_with(0, d.attribs()));
            if let Some(va) = d.fragment {
                self.shaders.program(Stage::Fragment, va, &d.fragment_options(1));
            }
            skipped("a draw")
        }
        pub fn dispatch(&mut self, _d: &Dispatch) {
            skipped("a compute launch")
        }
    }
}

/// The device presents at 60 Hz.
#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_refresh_mhz() -> u32 {
    if available() { 60000 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn switch1_display_poll() {}

/// Player one. The device button order matches the low sixteen Npad bits.
///
/// # Safety
/// `sticks` points to four writable i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_input(sticks: *mut i32) -> u64 {
    let mut axes = [0i32; 4];
    // SAFETY: the device writes exactly four axes.
    let buttons = unsafe { pal_pad_read(axes.as_mut_ptr()) };
    for [x, y] in axes.as_chunks_mut::<2>().0 {
        if (*x as f64).hypot(*y as f64) < 0.12 * 32767. {
            *x = 0;
            *y = 0;
        }
    }
    // SAFETY: the caller supplies four writable i32.
    unsafe { sticks.copy_from_nonoverlapping(axes.as_ptr(), 4) };
    u64::from(buttons)
}

unsafe extern "C" {
    fn beside_image(out: *mut c_char, size: usize, name: *const c_char);
    fn pal_pad_read(axes: *mut i32) -> u32;
    fn pal_video_present(pixels: *const u8, width: u32, height: u32, pitch: u32) -> i32;
    fn pal_media_available() -> i32;
}

/// Screenshot directory when enabled: `THESEUS_SCREENSHOT=<dir>`, or a `shots/.enabled` marker
/// beside the image (created by the runner for `--shots`; uses a regular-file read because `stat`
/// directory checks fail on the console).
pub(crate) fn shots_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if let Some(dir) = std::env::var_os("THESEUS_SCREENSHOT").filter(|v| !v.is_empty()) {
            let path = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&path);
            return Some(path);
        }
        let mut out = [0 as c_char; 4096];
        // SAFETY: the buffer's size is passed; the name is a C string.
        unsafe { beside_image(out.as_mut_ptr(), out.len(), c"shots".as_ptr()) };
        // SAFETY: beside_image wrote a terminated string.
        let path = PathBuf::from(unsafe { CStr::from_ptr(out.as_ptr()) }.to_string_lossy().into_owned());
        std::fs::read(path.join(".enabled")).is_ok().then_some(path)
    })
    .as_ref()
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

pub(crate) fn present(mem: usize, area: [u32; 4], flip_v: bool, read: impl FnOnce(&mut Vec<u8>)) {
    let [_, _, width, height] = area;
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static PIXELS: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
    let n = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if !available() {
        if n == 1 || n.is_multiple_of(600) {
            eprintln!("theseus: switch1: frame {n} ({width}x{height}), not shown");
        }
        return;
    }
    // Since the last report: when it was, and the time spent reading frames and handing them on.
    static STATS: std::sync::Mutex<Option<(std::time::Instant, f64, f64)>> = std::sync::Mutex::new(None);
    struct ShotState {
        started: std::time::Instant,
        last: Option<(u64, u64)>,
    }
    static SHOT: std::sync::Mutex<Option<ShotState>> = std::sync::Mutex::new(None);
    let t0 = std::time::Instant::now();
    #[cfg(not(feature = "renderer"))]
    let _ = (mem, flip_v);
    #[cfg(feature = "renderer")]
    let shot_due = shots_dir().is_some_and(|_| {
        let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert(ShotState { started: t0, last: None });
        let second = t0.duration_since(state.started).as_secs();
        state.last.is_none_or(|(s, _)| s != second)
    });

    #[cfg(feature = "renderer")]
    if !shot_due && crate::gpu::present_frame(mem, area, flip_v) {
        let t2 = std::time::Instant::now();
        crate::perf::add_ns(&crate::perf::PRESENT_SHOW_NS, (t2 - t0).as_nanos() as u64);
        crate::perf::frame();
        let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
        let (since, reading, showing) = stats.get_or_insert((t0, 0., 0.));
        *showing += (t2 - t0).as_secs_f64();
        if n == 1 || n.is_multiple_of(120) {
            let secs = (t2 - *since).as_secs_f64();
            let frames = if n == 1 { 1. } else { 120. };
            eprintln!(
                "theseus: switch1: frame {n} ({width}x{height}) direct GPU present; {:.1} frames/s, \
                 {:.1} ms reading and {:.1} ms showing each",
                frames / secs.max(1e-3),
                *reading * 1e3 / frames,
                *showing * 1e3 / frames
            );
            *stats = Some((t2, 0., 0.));
        }
        return;
    }

    let mut pixels = PIXELS.lock().unwrap_or_else(|e| e.into_inner());
    read(&mut pixels);
    let t1 = std::time::Instant::now();
    #[cfg(feature = "renderer")]
    let shown_gpu = crate::gpu::present_frame(mem, area, flip_v) || crate::gpu::present_pixels(&pixels, width, height);
    #[cfg(not(feature = "renderer"))]
    let shown_gpu = false;
    if !shown_gpu {
        // SAFETY: tightly packed RGBA8, valid until the synchronous copy returns.
        unsafe { pal_video_present(pixels.as_ptr(), width, height, width * 4) };
    }
    let t2 = std::time::Instant::now();
    #[cfg(feature = "renderer")]
    {
        crate::perf::add_ns(&crate::perf::PRESENT_READ_NS, (t1 - t0).as_nanos() as u64);
        crate::perf::add_ns(&crate::perf::PRESENT_SHOW_NS, (t2 - t1).as_nanos() as u64);
        crate::perf::frame();
    }
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, reading, showing) = stats.get_or_insert((t0, 0., 0.));
    *reading += (t1 - t0).as_secs_f64();
    *showing += (t2 - t1).as_secs_f64();
    static REPORTED_VARIATION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED_VARIATION.load(Ordering::Relaxed)
        && pixels.as_chunks::<4>().0.iter().step_by(97).any(|p| p[..3] != pixels[..3])
    {
        REPORTED_VARIATION.store(true, Ordering::Relaxed);
        eprintln!("theseus: switch1: frame {n} ({width}x{height}) first sampled RGB variation");
    }
    if let Some(dir) = shots_dir() {
        let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert(ShotState { started: t0, last: None });
        let second = t2.duration_since(state.started).as_secs();
        if state.last.is_none_or(|(s, _)| s != second) {
            let hash = fnv(&pixels);
            if state.last.is_none_or(|(_, h)| h != hash) {
                let path = dir.join(format!("frame-{second:05}.png"));
                if let Err(e) = std::fs::write(&path, crate::png::encode(&pixels, width, height)) {
                    eprintln!("theseus: switch1: {}: {e}", path.display());
                }
            }
            state.last = Some((second, hash));
        }
    }
    if n == 1 || n.is_multiple_of(120) {
        let varied = pixels.as_chunks::<4>().0.iter().step_by(97).any(|p| p[..3] != pixels[..3]);
        let secs = (t2 - *since).as_secs_f64();
        let frames = if n == 1 { 1. } else { 120. };
        eprintln!(
            "theseus: switch1: frame {n} ({width}x{height}), sampled RGB varies: {varied}, first pixel {:02x?}; {:.1} frames/s, \
             {:.1} ms reading and {:.1} ms showing each",
            &pixels[..4],
            frames / secs.max(1e-3),
            *reading * 1e3 / frames,
            *showing * 1e3 / frames
        );
        *stats = Some((t2, 0., 0.));
    }
}

fn available() -> bool {
    // SAFETY: no arguments.
    unsafe { pal_media_available() != 0 }
}

unsafe extern "C" {
    fn pal_audio_open(rate: u32, channels: u32) -> *mut c_void;
    fn pal_audio_put(stream: *mut c_void, samples: *const i16, frames: u32, channels: u32);
    fn pal_audio_queued(stream: *mut c_void) -> u32;
}

#[unsafe(no_mangle)]
pub extern "C" fn switch1_audio_open(rate: u32, channels: u32) -> *mut c_void {
    // SAFETY: the device validates the requested format.
    unsafe { pal_audio_open(rate, channels) }
}

/// # Safety
/// The stream is open and samples contains frames * channels interleaved samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_put(stream: *mut c_void, samples: *const i16, frames: u32, channels: u32) {
    // SAFETY: the caller owns the samples until the synchronous copy returns.
    unsafe { pal_audio_put(stream, samples, frames, channels) }
}

/// # Safety
/// The stream came from switch1_audio_open and is non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_audio_queued(stream: *mut c_void) -> u32 {
    // SAFETY: the caller supplies a live stream.
    unsafe { pal_audio_queued(stream) }
}

static SHOT_START: OnceLock<std::time::Instant> = OnceLock::new();

/// 1 when `--shots` capture is on and no screenshot was taken this second, for presenters that
/// read frames back only when one is due (runtime/nvn_gnm.c).
#[unsafe(no_mangle)]
pub extern "C" fn switch1_shot_due() -> i32 {
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    if shots_dir().is_none() {
        return 0;
    }
    let second = SHOT_START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    (LAST.swap(second, Ordering::Relaxed) != second) as i32
}

/// Writes RGBA8 rows `pitch` bytes apart as this second's screenshot.
///
/// # Safety
/// `pixels` holds `height` rows of `pitch` bytes, `pitch >= 4 * width`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_shot(pixels: *const u8, width: u32, height: u32, pitch: u32) {
    let Some(dir) = shots_dir() else { return };
    let second = SHOT_START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let mut packed = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height as usize {
        // SAFETY: the caller passes `height` rows of `pitch` bytes.
        let row = unsafe { std::slice::from_raw_parts(pixels.add(y * pitch as usize), width as usize * 4) };
        packed.extend_from_slice(row);
    }
    // Displays ignore alpha; titles leave anything in it.
    packed.as_chunks_mut::<4>().0.iter_mut().for_each(|p| p[3] = 0xff);
    let path = dir.join(format!("frame-{second:05}.png"));
    if let Err(e) = std::fs::write(&path, crate::png::encode(&packed, width, height)) {
        eprintln!("theseus: switch1: {}: {e}", path.display());
    }
}

/// Writes RGBA8 rows `pitch` bytes apart as `<shots>/<name>` (runtime/nvn_gnm.c debugging dumps).
///
/// # Safety
/// `name` is a C string; `pixels` holds `height` rows of `pitch` bytes, `pitch >= 4 * width`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_dump(name: *const c_char, pixels: *const u8, width: u32, height: u32, pitch: u32) {
    let Some(dir) = shots_dir() else { return };
    // SAFETY: the caller passes a C string.
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
    let mut packed = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height as usize {
        // SAFETY: the caller passes `height` rows of `pitch` bytes.
        packed.extend_from_slice(unsafe {
            std::slice::from_raw_parts(pixels.add(y * pitch as usize), width as usize * 4)
        });
    }
    let path = dir.join(name);
    if let Err(e) = std::fs::write(&path, crate::png::encode(&packed, width, height)) {
        eprintln!("theseus: switch1: {}: {e}", path.display());
    }
}
