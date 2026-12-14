//! Per-second counters of where the renderer's time goes, printed with THESEUS_TRACE_PERF=1.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub static FRAMES: AtomicU64 = AtomicU64::new(0);
pub static DRAWS: AtomicU64 = AtomicU64::new(0);
pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
pub static FINISHES: AtomicU64 = AtomicU64::new(0);
pub static FINISH_NS: AtomicU64 = AtomicU64::new(0);
pub static FENCE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static WRITEBACK_NS: AtomicU64 = AtomicU64::new(0);
pub static BLIT_COLOR_CALLS: AtomicU64 = AtomicU64::new(0);
pub static BLIT_COLOR_NS: AtomicU64 = AtomicU64::new(0);
pub static HALF_DEPTH_CALLS: AtomicU64 = AtomicU64::new(0);
pub static HALF_DEPTH_NS: AtomicU64 = AtomicU64::new(0);
pub static PRESENT_READ_NS: AtomicU64 = AtomicU64::new(0);
pub static PRESENT_SHOW_NS: AtomicU64 = AtomicU64::new(0);
pub static SLOT_WAITS_NS: AtomicU64 = AtomicU64::new(0);
pub static GPU_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static HASHES: AtomicU64 = AtomicU64::new(0);
/// Texture checks that found no write to the memory since the last hash.
pub static HASHES_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub static HASH_BYTES: AtomicU64 = AtomicU64::new(0);
pub static HASH_NS: AtomicU64 = AtomicU64::new(0);
pub static UPLOADS: AtomicU64 = AtomicU64::new(0);
pub static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub static DRAW_NS: AtomicU64 = AtomicU64::new(0);
pub static PASSES: AtomicU64 = AtomicU64::new(0);
pub static BARRIERS: AtomicU64 = AtomicU64::new(0);
pub static SHADER_NS: AtomicU64 = AtomicU64::new(0);
/// Why the GPU was waited for: a pending readback, a compute writeback, a draw after a compute launch, a flush of a target.
/// Writes on the GPU's behalf that waited for queued work reading the memory in place.
pub static ZERO_COPY_WAITS: AtomicU64 = AtomicU64::new(0);
/// Target writebacks done, and those dropped because newer targets cover their memory.
pub static WRITEBACKS: AtomicU64 = AtomicU64::new(0);
pub static WRITEBACKS_DROPPED: AtomicU64 = AtomicU64::new(0);
pub static WHY: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

pub fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Relaxed);
}

/// The time now, for [`since`], when the counters are printed: reading the clock costs.
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Adds the time since `t` to `c`.
pub fn since(c: &AtomicU64, t: Option<Instant>) {
    if let Some(t) = t {
        add(c, t.elapsed().as_nanos() as u64);
    }
}

fn enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| {
        if std::env::var_os("THESEUS_TRACE_PERF").is_some() {
            return true;
        }
        #[cfg(not(feature = "host"))]
        {
            use std::ffi::{CStr, c_char};
            unsafe extern "C" {
                fn beside_image(out: *mut c_char, size: usize, name: *const c_char);
            }
            let mut out = [0 as c_char; 4096];
            // SAFETY: the buffer's size is passed; the name is a C string.
            unsafe { beside_image(out.as_mut_ptr(), out.len(), c"perf.enabled".as_ptr()) };
            // SAFETY: beside_image wrote a terminated string.
            let path = unsafe { CStr::from_ptr(out.as_ptr()) }.to_string_lossy().into_owned();
            std::fs::read(path).is_ok()
        }
        #[cfg(feature = "host")]
        false
    })
}

/// Called once per presented frame: prints the counters each second.
pub fn frame() {
    if !enabled() {
        return;
    }
    FRAMES.fetch_add(1, Relaxed);
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    let mut last = LAST.lock().unwrap();
    let now = Instant::now();
    let l = last.get_or_insert(now);
    if now.duration_since(*l).as_secs_f64() < 1.0 {
        return;
    }
    let dt = now.duration_since(*l).as_secs_f64();
    *l = now;
    let g = |c: &AtomicU64| c.swap(0, Relaxed);
    let ms = |ns: u64| ns as f64 / 1e6;
    let frames = g(&FRAMES);
    let draw_ms = ms(g(&DRAW_NS));
    let blit_c = g(&BLIT_COLOR_CALLS);
    let blit_ms = ms(g(&BLIT_COLOR_NS));
    let hd_c = g(&HALF_DEPTH_CALLS);
    let hd_ms = ms(g(&HALF_DEPTH_NS));
    let fence_ms = ms(g(&FENCE_WAIT_NS));
    let wb_ms = ms(g(&WRITEBACK_NS));
    let pread_ms = ms(g(&PRESENT_READ_NS));
    let pshow_ms = ms(g(&PRESENT_SHOW_NS));
    let gpu_ms = ms(g(&GPU_WAIT_NS));
    eprintln!(
        "[perf] t={:.0}s fps {:.1} | draws {} passes {} barriers {} dispatches {} submits {} | finish {}x {:.0}ms (fence {:.0}ms wb {:.0}ms; readback {} writeback {} sync {} flush {}) | blitC {}x {:.0}ms halfD {}x {:.0}ms | present read {:.0}ms show {:.0}ms | writebacks {} dropped {} zero-copy waits {} | slot wait {:.0}ms gpu {:.0}ms | draw {:.0}ms shader {:.0}ms | hash {}x {}MB {:.0}ms unwritten {}x | upload {}x {:.0}ms | {frames} frames {:.2}ms/frame draw {:.2}ms/frame gpu {:.2}ms/frame",
        now.duration_since(start).as_secs_f64(),
        frames as f64 / dt,
        g(&DRAWS),
        g(&PASSES),
        g(&BARRIERS),
        g(&DISPATCHES),
        g(&SUBMITS),
        g(&FINISHES),
        ms(g(&FINISH_NS)),
        fence_ms,
        wb_ms,
        g(&WHY[0]),
        g(&WHY[1]),
        g(&WHY[2]),
        g(&WHY[3]),
        blit_c,
        blit_ms,
        hd_c,
        hd_ms,
        pread_ms,
        pshow_ms,
        g(&WRITEBACKS),
        g(&WRITEBACKS_DROPPED),
        g(&ZERO_COPY_WAITS),
        ms(g(&SLOT_WAITS_NS)),
        gpu_ms,
        draw_ms,
        ms(g(&SHADER_NS)),
        g(&HASHES),
        g(&HASH_BYTES) >> 20,
        ms(g(&HASH_NS)),
        g(&HASHES_SKIPPED),
        g(&UPLOADS),
        ms(g(&UPLOAD_NS)),
        dt * 1000.0 / frames as f64,
        draw_ms / frames as f64,
        gpu_ms / frames as f64,
    );
}
