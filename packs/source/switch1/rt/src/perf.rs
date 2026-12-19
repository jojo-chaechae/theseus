//! Per-second counters of where the renderer's time goes, printed with THESEUS_TRACE_PERF=1.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Rust heap allocations and their bytes, counted always (one relaxed add each).
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

struct Counting;

// SAFETY: forwards to the system allocator unchanged.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, Relaxed);
        // SAFETY: the caller's layout.
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        // SAFETY: allocated above with `l`.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, Relaxed);
        // SAFETY: the caller's layout.
        unsafe { std::alloc::System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(n as u64, Relaxed);
        // SAFETY: allocated above with `l`.
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Device memory allocations by where the renderer made them: readback and staging buffers,
/// stream buffers of their own and stream chunks, targets, textures, other.
pub static DEVICE_SITES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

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
pub static IDX_NS: AtomicU64 = AtomicU64::new(0);
pub static INDICES_NS: AtomicU64 = AtomicU64::new(0);
pub static TEX_NS: AtomicU64 = AtomicU64::new(0);
pub static VB_NS: AtomicU64 = AtomicU64::new(0);
pub static DESC_NS: AtomicU64 = AtomicU64::new(0);
pub static PIPE_NS: AtomicU64 = AtomicU64::new(0);
pub static CMD_NS: AtomicU64 = AtomicU64::new(0);
pub static REPLAY_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_NS: AtomicU64 = AtomicU64::new(0);
pub static SEND_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static RUN_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static DISPLAY_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static RENDER_LOCK_NS: AtomicU64 = AtomicU64::new(0);
pub static PRESENT_LOCK_NS: AtomicU64 = AtomicU64::new(0);
pub static RETIRE_LOCK_NS: AtomicU64 = AtomicU64::new(0);
pub static RETIRE_NS: AtomicU64 = AtomicU64::new(0);
/// Draw-path detail: attachments, constant buffer copies, descriptor writes, the program
/// lookups and what follows the draw's commands.
pub static ATT_NS: AtomicU64 = AtomicU64::new(0);
pub static CBUF_NS: AtomicU64 = AtomicU64::new(0);
pub static TPL_NS: AtomicU64 = AtomicU64::new(0);
pub static PROG_NS: AtomicU64 = AtomicU64::new(0);
pub static POST_NS: AtomicU64 = AtomicU64::new(0);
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

/// The time now, for [`since`], when the counters are printed. On x86-64 it is the time-stamp
/// counter: reading the system clock is a system call on some hosts (the PS4's costs more than
/// a draw's bookkeeping), which made the profiled frame rate half the real one.
pub fn start() -> Option<u64> {
    timing().then(ticks)
}

/// Whether the timers run: not when the file says `fps`, which counts frames only, to see the
/// frame rate without what timing costs.
fn timing() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| enabled() && MODE.get().is_none_or(|m| m.trim() != "fps"))
}

static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Adds the time since `t` to `c`, in ticks: converting is left to the report, since it cost
/// more than reading the counter at ~20 timers per draw.
pub fn since(c: &AtomicU64, t: Option<u64>) {
    if let Some(t) = t {
        add(c, ticks().wrapping_sub(t));
    }
}

/// Adds `ns` nanoseconds to the timer `c`.
#[cfg(not(feature = "host"))]
pub fn add_ns(c: &AtomicU64, ns: u64) {
    add(c, (ns as f64 * tick_rate()) as u64);
}

#[cfg(target_arch = "x86_64")]
fn ticks() -> u64 {
    // SAFETY: rdtsc has no preconditions.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Ticks per nanosecond; the counter's rate is measured against the clock once.
#[cfg(target_arch = "x86_64")]
fn tick_rate() -> f64 {
    static PER_NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *PER_NS.get_or_init(|| {
        let (i, c) = (Instant::now(), ticks());
        std::thread::sleep(std::time::Duration::from_millis(20));
        (ticks() - c) as f64 / i.elapsed().as_nanos() as f64
    })
}

#[cfg(not(target_arch = "x86_64"))]
fn ticks() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[cfg(not(target_arch = "x86_64"))]
fn tick_rate() -> f64 {
    1.0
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
            std::fs::read_to_string(path).map(|m| _ = MODE.set(m)).is_ok()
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
    let rate = tick_rate();
    let ms = |t: u64| t as f64 / rate / 1e6;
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
    #[cfg(not(feature = "host"))]
    let (
        guest_fence_ms,
        guest_fence_calls,
        guest_vsync_ms,
        guest_vsync_calls,
        guest_buf_ms,
        guest_buf_calls,
        guest_event_ms,
        guest_event_calls,
    ) = unsafe {
        let mut v = [0u64; 8];
        perf_take(v.as_mut_ptr());
        let ms = |ns: u64| ns as f64 / 1e6; // the C side counts nanoseconds
        (ms(v[0]), v[1], ms(v[2]), v[3], ms(v[4]), v[5], ms(v[6]), v[7])
    };
    #[cfg(feature = "host")]
    let (
        guest_fence_ms,
        guest_fence_calls,
        guest_vsync_ms,
        guest_vsync_calls,
        guest_buf_ms,
        guest_buf_calls,
        guest_event_ms,
        guest_event_calls,
    ) = (0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0);
    eprintln!(
        "[perf] t={:.0}s fps {:.1} | draws {} passes {} barriers {} dispatches {} submits {} | finish {}x {:.0}ms (fence {:.0}ms wb {:.0}ms; readback {} writeback {} sync {} flush {}) | blitC {}x {:.0}ms halfD {}x {:.0}ms | present read {:.0}ms show {:.0}ms | writebacks {} dropped {} zero-copy waits {} | slot wait {:.0}ms gpu {:.0}ms | draw {:.0}ms shader {:.0}ms | cpu idx {:.1} ind {:.1} tex {:.1} vb {:.1} desc {:.1} pipe {:.1} cmd {:.1}ms | hash {}x {}MB {:.0}ms unwritten {}x | upload {}x {:.0}ms | {frames} frames {:.2}ms/frame draw {:.2}ms/frame gpu {:.2}ms/frame",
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
        ms(g(&IDX_NS)),
        ms(g(&INDICES_NS)),
        ms(g(&TEX_NS)),
        ms(g(&VB_NS)),
        ms(g(&DESC_NS)),
        ms(g(&PIPE_NS)),
        ms(g(&CMD_NS)),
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
    eprintln!(
        "[perf2] replay {:.0}ms decode {:.0}ms sendw {:.0}ms runw {:.0}ms | guest fence {:.0}ms/{} vsync {:.0}ms/{} buf {:.0}ms/{} evt {:.0}ms/{} | display wait {:.0}ms | retire {:.0}ms lock {:.0}ms | locks render {:.0}ms present {:.0}ms | vk wait {:.0}ms",
        ms(g(&REPLAY_NS)),
        ms(g(&DECODE_NS)),
        ms(g(&SEND_WAIT_NS)),
        ms(g(&RUN_WAIT_NS)),
        guest_fence_ms,
        guest_fence_calls,
        guest_vsync_ms,
        guest_vsync_calls,
        guest_buf_ms,
        guest_buf_calls,
        guest_event_ms,
        guest_event_calls,
        ms(g(&DISPLAY_WAIT_NS)),
        ms(g(&RETIRE_NS)),
        ms(g(&RETIRE_LOCK_NS)),
        ms(g(&RENDER_LOCK_NS)),
        ms(g(&PRESENT_LOCK_NS)),
        gpu_ms,
    );
    eprintln!(
        "[perf4] draw detail: programs {:.0}ms attachments {:.0}ms cbuf copies {:.0}ms descriptor writes {:.0}ms after {:.0}ms | rust allocs {} ({:.1}MB) | device allocs {} ({:.1}MB) by site {:?}",
        ms(g(&PROG_NS)),
        ms(g(&ATT_NS)),
        ms(g(&CBUF_NS)),
        ms(g(&TPL_NS)),
        ms(g(&POST_NS)),
        g(&ALLOCS),
        g(&ALLOC_BYTES) as f64 / 1e6,
        g(&vulkan::ALLOCATIONS),
        g(&vulkan::ALLOCATED_BYTES) as f64 / 1e6,
        DEVICE_SITES.each_ref().map(g),
    );
}

#[cfg(not(feature = "host"))]
unsafe extern "C" {
    fn perf_take(out: *mut u64);
}
