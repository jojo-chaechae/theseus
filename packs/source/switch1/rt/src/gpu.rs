//! The GPU's command processor. A submission is a list of GPFIFO entries, each naming a command
//! list (pushbuffer) in GPU memory. A command list is a stream of method calls: a header word
//!   bits 0-12 method, 13-15 subchannel, 16-28 count (or immediate data), 29-31 mode
//! followed by the values. Methods below 0x40 go to the channel itself (binding classes to
//! subchannels, semaphores, syncpoints); the rest go to the engine bound to the subchannel.
//!
//! The 3D engine's methods from 0xe00 call macros ([`switch1_gpu::mme`]); what a macro sends
//! runs like any other method. What runs besides: semaphore releases and reports (the CPU polls
//! them), inline-to-memory uploads, pitch-linear copies, and clears and draws, which
//! [`crate::render`] does on the host GPU. Compute, 2D and every other engine method only set
//! registers; the work they start is not done (docs/dev/debt.md).

use crate::render::{self, ColorClear, DepthClear, Dispatch, Draw, Layout, Renderer, Surface};
use std::ffi::{CString, c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use switch1_gpu::mme::{self, Mme};
use switch1_gpu::shader;

unsafe extern "C" {
    fn gpu_translate(va: u64, size: u64) -> *mut c_void;
    fn gpu_mapped(va: u64, size: u64) -> u64;
    fn gpu_maps_read(lock: i32);
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

pub(crate) fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: gpu: %s".as_ptr(), m.as_ptr()) }
}

/// The renderer, made on first use. Taken after [`STATE`] when both are.
static RENDER: Mutex<Option<Renderer>> = Mutex::new(None);

fn renderer() -> std::sync::MutexGuard<'static, Option<Renderer>> {
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    if r.is_none() {
        let new = Renderer::new(crate::host_gpu());
        let c = new.completion();
        std::thread::Builder::new()
            .name("gpu completion".into())
            .spawn(move || {
                c.run(|f| {
                    if let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                        f(r)
                    }
                })
            })
            .unwrap_or_else(|e| fatal(format!("the GPU completion thread: {e}")));
        *r = Some(new);
    }
    r
}

/// Writes what the GPU rendered into `size` bytes of guest memory at host address `host` back
/// to it, for a reader outside the GPU.
pub fn flush(host: usize, size: usize) {
    let _maps = MapsRead::new();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = r.as_mut() {
        r.flush(host, size);
    }
}

/// Runs `f` with the image (see [`Renderer::frame`]) holding `area` of the frame at host address
/// `host`, if the GPU has it and memory does not. The image lives until `f` returns.
pub fn with_frame<R>(host: usize, area: [u32; 4], f: impl FnOnce(vulkan::ash::vk::Image) -> R) -> Option<R> {
    let _maps = MapsRead::new();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    let image = r.as_mut()?.frame(host, area)?;
    Some(f(image))
}

/// Lets the guest see `d` (a semaphore or report written, a syncpoint increment reached) once the
/// work before it is done: now, or from the completion thread.
fn complete(d: render::Done) {
    let d = match RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        Some(r) => r.later(d),
        None => Some(d),
    };
    if let Some(d) = d {
        d.run();
    }
}

/// For a semaphore acquire whose value is not in memory yet: waits for the GPU's work and runs
/// what waited for it, in case a release among that is what it waits for.
fn drain() {
    if let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.drain();
    }
}

/// Makes guest memory current for a reader outside the GPU's work (a copy).
fn settle(host: *mut u8, size: usize) {
    if let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.settle(host as usize, size);
    }
}

/// Waits for queued work that reads the `size` bytes at `host` in place before the GPU's work
/// being decoded changes them.
fn before_write(host: *mut u8, size: usize) {
    if size != 0
        && crate::host::read_in_flight(host as usize, size)
        && let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        r.before_write(host as usize, size);
    }
}

/// A word written when the work before it is done.
fn release_u32(va: u64, v: u32) {
    complete(render::Done::Word(translate(va, 4) as usize, v));
}

/// A four-word semaphore or report (value, then timestamp) written when the work before it is done.
fn release_long(va: u64, v: u64) {
    complete(render::Done::Long(translate(va, 16) as usize, v));
}

/// A semaphore acquire: `ok` on what memory holds. If it fails, waits for the GPU's work (a
/// release among it may be what it waits for), then for the CPU, which runs on meanwhile.
fn acquire(what: &str, va: u64, payload: u32, ok: impl Fn(u32) -> bool) {
    if ok(read_u32(va)) {
        return;
    }
    drain();
    let start = Instant::now();
    loop {
        let have = read_u32(va);
        if ok(have) {
            return;
        }
        if start.elapsed().as_secs() >= 10 {
            stuck_acquire(what, va, payload, have);
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
}

const CLASS_2D: u32 = 0x902d;
const CLASS_INLINE: u32 = 0xa140; // inline-to-memory
const CLASS_DMA: u32 = 0xb0b5; // copy engine
const CLASS_3D: u32 = 0xb197;
const CLASS_COMPUTE: u32 = 0xb1c0;

const NREGS: usize = 0x1000;
const MACRO_METHODS: u32 = 0xe00;

struct State {
    cls: [u32; 8],
    /// The register file of each subchannel's engine, by method number.
    regs: Vec<[u32; NREGS]>,
    host: [u32; 0x40],
    /// An inline-to-memory upload in progress: where the next word goes, bytes left.
    upload: *mut u8,
    upload_left: u32,
    upload_sub: usize,
    mme: Arc<Mme>,
    /// A macro call collecting its parameters: the macro and its subchannel; the parameters.
    call: Option<(usize, usize)>,
    params: Vec<u32>,
    draw: DrawState,
    dump: Option<std::path::PathBuf>,
    dumped: std::collections::HashSet<u64>,
    trace: u32,
    /// Constant buffers bound per stage (vertex, tessellation control and evaluation, geometry,
    /// pixel), by slot:
    /// address and size.
    cbufs: [[(u64, u32); 18]; 5],
    /// Guest memory the GPU wrote since the last draw: host address and size.
    dirty: Vec<(usize, usize)>,
}

#[derive(Default)]
struct DrawState {
    indexed: bool,
    instanced: bool,
    instances: u32,
}

/// A shader program: its header and code, up to the branch to itself that ends it (at most 1 MiB).
pub(crate) fn read_program(va: u64) -> Vec<u8> {
    read_code(va, 0x50)
}

/// The program at `va` up to its end marker, which comes after its first `header` bytes: 0x50
/// for a graphics program, 0 for a compute one.
pub(crate) fn read_code(va: u64, header: usize) -> Vec<u8> {
    const SELF_BRANCH: [u64; 2] = [0xe240_0fff_ff87_000f, 0xe240_0fff_ff07_000f];
    let mut out = Vec::with_capacity(0x400);
    while out.len() < 1 << 20 {
        // SAFETY: mapped guest memory (an unmapped page stops the program).
        let block = unsafe { std::slice::from_raw_parts(translate(va + out.len() as u64, 0x100), 0x100) };
        let at = out.len();
        let end = block.chunks_exact(8).enumerate().position(|(i, w)| {
            at + i * 8 + 8 > header && SELF_BRANCH.contains(&u64::from_le_bytes(w.try_into().unwrap()))
        });
        match end {
            Some(i) => {
                out.extend_from_slice(&block[..i * 8 + 8]);
                return out;
            }
            None => out.extend_from_slice(block),
        }
    }
    fatal(format!("a shader program at {va:#x} has no end within 1 MiB"))
}

// The state is only touched with the lock held, on the GPU thread.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// GPU timestamps count at 19.2 MHz.
pub(crate) fn gpu_ticks() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let ns = START.get_or_init(Instant::now).elapsed().as_nanos() as u64;
    ns / 625 * 12
}

fn va_of(hi: u32, lo: u32) -> u64 {
    ((hi & 0xff) as u64) << 32 | lo as u64
}

pub(crate) fn translate(va: u64, size: u64) -> *mut u8 {
    // SAFETY: nvdrv's page table lookup; an unmapped range stops the program.
    unsafe { gpu_translate(va, size) as *mut u8 }
}

/// How much of `size` bytes at `va` is mapped, in one piece from `va`.
pub(crate) fn mapped(va: u64, size: u64) -> u64 {
    // SAFETY: nvdrv's page table lookup.
    unsafe { gpu_mapped(va, size) }
}

fn read_u32(va: u64) -> u32 {
    // SAFETY: four bytes of mapped, aligned guest memory.
    unsafe { (*(translate(va, 4) as *const AtomicU32)).load(Ordering::Acquire) }
}

fn write_u32(va: u64, v: u32) {
    // SAFETY: as above.
    unsafe { (*(translate(va, 4) as *const AtomicU32)).store(v, Ordering::Release) }
}

/// The GPU has waited 10 s for memory nothing wrote.
fn stuck_acquire(what: &str, va: u64, want: u32, have: u32) -> ! {
    fatal(format!("{what} on {va:#x} waits for {want:#x}, memory holds {have:#x}"))
}

impl State {
    fn new() -> State {
        let trace = std::env::var("THESEUS_TRACE_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        State {
            cls: [0; 8],
            regs: vec![[0; NREGS]; 8],
            host: [0; 0x40],
            upload: std::ptr::null_mut(),
            upload_left: 0,
            upload_sub: 0,
            mme: Arc::default(),
            call: None,
            params: Vec::new(),
            draw: DrawState::default(),
            dump: std::env::var_os("THESEUS_DUMP_SHADERS").map(std::path::PathBuf::from),
            dumped: Default::default(),
            trace,
            cbufs: [[(0, 0); 18]; 5],
            dirty: vec![],
        }
    }

    /// The GPU wrote `len` bytes of guest memory at host address `host`.
    fn wrote(&mut self, host: *mut u8, len: usize) {
        let host = host as usize;
        if let Some(last) = self.dirty.last_mut()
            && last.0 + last.1 == host
        {
            last.1 += len;
            return;
        }
        self.dirty.push((host, len));
    }

    /// BindGroups' ConstantBuffer (0x904 + 8 g, stage g): bit 0 valid, 4-8 the slot. The buffer
    /// is the one ConstantBufferSize/Address (0x8e0-0x8e2) select.
    fn bind_cbuf(&mut self, sub: usize, g: usize, v: u32) {
        let r = &self.regs[sub];
        let slot = (v >> 4 & 0x1f) as usize;
        if slot >= 18 {
            fatal(format!("constant buffer slot {slot}"));
        }
        self.cbufs[g][slot] = if v & 1 != 0 { (va_of(r[0x8e1], r[0x8e2]), r[0x8e0]) } else { (0, 0) };
    }

    fn host_method(&mut self, sub: usize, m: u32, v: u32) {
        self.host[m as usize] = v;
        match m {
            0x00 => self.cls[sub] = v & 0xffff, // BindObject: the class on this subchannel
            0x07 => {
                // SemaphoreOperation: on SemaphoreAddressHigh/Low (4/5), payload (6)
                let va = va_of(self.host[4], self.host[5]);
                let (payload, op) = (self.host[6], v & 0x1f);
                let what = "a channel semaphore acquire";
                match op {
                    2 if v >> 24 & 1 != 0 => release_u32(va, payload),
                    2 => release_long(va, payload as u64),
                    1 => acquire(what, va, payload, |have| have == payload), // equal
                    4 => acquire(what, va, payload, |have| (have.wrapping_sub(payload) as i32) >= 0), // greater or equal
                    8 => acquire(what, va, payload, |have| have & payload != 0),                      // and
                    _ => fatal(format!("channel semaphore operation {v:#x} is not implemented")),
                }
            }
            // Nop (2), interrupts, cache flushes, WaitForIdle (0x1e) and the rest change nothing
            // here. Syncpoint operations (0x1c/0x1d) are accounted for by the submission's fence
            // flags.
            _ => {}
        }
    }

    /// Inline-to-memory: LaunchDma (0x6c) starts an upload of LineLengthIn (0x60) x LineCount
    /// (0x61) bytes to OffsetOut (0x62/0x63), whose words come with LoadInlineData (0x6d). The 3D
    /// and compute engines carry the same methods.
    fn inline_launch(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let (len, lines) = (r[0x60], r[0x61]);
        let dst = va_of(r[0x62], r[0x63]);
        if v & 1 == 0 {
            fatal("an inline upload into a block-linear surface is not implemented".into());
        }
        if lines > 1 && r[0x64] != len {
            fatal(format!("an inline upload with pitch {:#x} for lines of {len:#x} bytes is not implemented", r[0x64]));
        }
        let bytes = len as u64 * lines as u64;
        self.upload = if bytes != 0 { translate(dst, bytes) } else { std::ptr::null_mut() };
        before_write(self.upload, bytes as usize);
        self.wrote(self.upload, bytes as usize);
        self.upload_left = bytes as u32;
        self.upload_sub = sub;
    }

    fn inline_data(&mut self, sub: usize, v: u32) {
        if self.upload_left == 0 || self.upload_sub != sub {
            fatal("inline data without an upload".into());
        }
        let n = self.upload_left.min(4) as usize;
        // SAFETY: the upload's remaining bytes are mapped (translated at its launch).
        unsafe {
            std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), self.upload, n);
            self.upload = self.upload.add(n);
        }
        self.upload_left -= n as u32;
    }

    /// 3D and compute ReportSemaphore (0x6c0-0x6c3): address, payload, then the operation:
    /// bits 0-1 release, acquire, report counter, trap; 28 one word instead of value + timestamp.
    fn report(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let va = va_of(r[0x6c0], r[0x6c1]);
        let payload = r[0x6c2];
        let short = v >> 28 & 1 != 0;
        let put = |value: u64| if short { release_u32(va, value as u32) } else { release_long(va, value) };
        match v & 3 {
            0 => put(payload as u64),
            1 => acquire("a report semaphore acquire", va, payload, |have| have == payload),
            // Report counter: bits 23-27 which. 0 is the payload; nothing is drawn, so every count
            // is 0.
            2 => put(if v >> 23 & 0x1f == 0 { payload as u64 } else { 0 }),
            _ => fatal(format!("report operation {v:#x} is not implemented")),
        }
    }

    /// Copy engine LaunchDma (0xc0): bits 3-4 semaphore (none, one word, value + timestamp), 7/8
    /// the source/destination layout is pitch linear, 9 several lines. Offsets in (0x100/0x101)
    /// and out (0x102/0x103), pitches (0x104/0x105), LineLengthIn (0x106), LineCount (0x107);
    /// the semaphore (0x90/0x91, payload 0x92).
    fn dma_launch(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let len = r[0x106] as u64;
        let lines = if v >> 9 & 1 != 0 { r[0x107] } else { 1 };
        if v >> 7 & 1 != 0 && v >> 8 & 1 != 0 {
            let (src, dst) = (va_of(r[0x100], r[0x101]), va_of(r[0x102], r[0x103]));
            let (pitch_in, pitch_out) = (r[0x104] as u64, r[0x105] as u64);
            for i in 0..lines as u64 {
                if len != 0 {
                    let s = translate(src + i * pitch_in, len);
                    let d = translate(dst + i * pitch_out, len);
                    // What compute programs or targets wrote there has to be in memory.
                    settle(s, len as usize);
                    before_write(d, len as usize);
                    // SAFETY: both ranges are mapped; they may overlap.
                    unsafe { std::ptr::copy(s, d, len as usize) };
                    self.wrote(d, len as usize);
                }
            }
        } else if self.trace != 0 {
            eprintln!("[gpu] copy with a block-linear side dropped ({v:#x})");
        }
        let r = &self.regs[sub];
        let sva = va_of(r[0x90], r[0x91]);
        match v >> 3 & 3 {
            1 => release_u32(sva, r[0x92]),
            2 => release_long(sva, r[0x92] as u64),
            _ => {}
        }
    }

    /// ConstantBufferData (0x8e4-0x8f3): a word written to the constant buffer selected by
    /// ConstantBufferSize/Address (0x8e0-0x8e2) at ConstantBufferOffset (0x8e3), which moves on.
    fn constant_upload(&mut self, sub: usize, v: u32) {
        let r = &mut self.regs[sub];
        let (size, offset) = (r[0x8e0], r[0x8e3]);
        if offset + 4 > size {
            fatal(format!("a constant buffer upload at {offset:#x} past its size {size:#x}"));
        }
        let va = va_of(r[0x8e1], r[0x8e2]) + offset as u64;
        r[0x8e3] = offset + 4;
        before_write(translate(va, 4), 4);
        write_u32(va, v);
        self.wrote(translate(va, 4), 4);
    }

    /// DrawBegin (0x586), DrawEnd (0x585), IndexBufferCount (0x5f8), ClearSurface (0x674).
    /// A draw is indexed when IndexBufferCount was set since the last one; instanced draws set
    /// DrawBegin's instance field to "subsequent" and are issued at the next "first".
    fn draw_method(&mut self, sub: usize, m: u32, v: u32) {
        match m {
            0x5f8 => self.draw.indexed = true,
            0x586 => match v >> 26 & 3 {
                0 => {
                    self.flush_instanced(sub);
                    self.draw.instances = 1;
                    self.draw.instanced = false;
                }
                1 => {
                    self.draw.instances += 1;
                    self.draw.instanced = true;
                }
                _ => {}
            },
            0x585 => {
                if !self.draw.instanced {
                    self.issue_draw(sub, 1);
                }
            }
            _ => self.clear(sub, v),
        }
    }

    /// Render target `i` (0x200 + 0x10 i: address, width, height, format, tile mode), if it is
    /// one: RtControl's count (0x487) covers it and it has a format and an address.
    ///
    /// A layer of an array target (`layer` more than the base layer the target is set to) is a
    /// surface of its own: each lies a layer stride (word 7, in words) after the one before, and
    /// textures read the array back through guest memory.
    fn color_target(&self, sub: usize, i: usize, layer: u32) -> Option<Surface> {
        let r = &self.regs[sub];
        let rt = &r[0x200 + i * 0x10..];
        let (va, format, tile) = (va_of(rt[0], rt[1]), rt[4], rt[5]);
        let va = va + ((rt[8] + layer) as u64) * ((rt[7] as u64) << 2);
        if i >= (r[0x487] & 0xf) as usize || format == 0 || va == 0 {
            return None;
        }
        let Some((_, bpp, _)) = render::color_format(format) else {
            fatal(format!("render target format {format:#x} is not implemented"))
        };
        // A pitch-linear target's width is its pitch in bytes.
        let (width, layout) = if tile >> 12 & 1 != 0 {
            (rt[2] / bpp, Layout::Pitch(rt[2]))
        } else {
            (rt[2], Layout::Block(tile >> 4 & 0xf))
        };
        if rt[6] & 0xffff > 1 {
            fatal(format!("render target {i} has layers ({:#x}), which are not implemented", rt[6]));
        }
        Some(Surface { va, width, height: rt[3], format, depth: false, layout })
    }

    /// A 2D engine surface at register `b` (destination 0x80, source 0x8c): format, layout (1
    /// pitch), block size, depth, layer, pitch, width, height, address.
    fn surface_2d(&self, sub: usize, b: usize) -> Surface {
        let s = &self.regs[sub][b..b + 10];
        if s[3] > 1 || s[4] != 0 {
            fatal(format!("a 2D surface of depth {} or at layer {} is not implemented", s[3], s[4]));
        }
        if render::color_format(s[0]).is_none() {
            fatal(format!("2D surface format {:#x} is not implemented", s[0]));
        }
        let layout = if s[1] & 1 != 0 { Layout::Pitch(s[5]) } else { Layout::Block(s[2] >> 4 & 0xf) };
        Surface { va: va_of(s[8], s[9]), width: s[6], height: s[7], format: s[0], depth: false, layout }
    }

    /// PixelsFromMemorySrcY0's high word (0x237): copies a rectangle between surfaces, scaled by
    /// 32.32 fixed-point steps (Eden's `Fermi2D::Blit`; THIRD_PARTY.md). Operation (0xab) must be
    /// SrcCopy without clipping (0xa4).
    fn blit(&mut self, sub: usize) {
        let r = &self.regs[sub];
        if r[0xab] != 3 || r[0xa4] & 1 != 0 {
            fatal(format!("a 2D blit with operation {} or clipping ({}) is not implemented", r[0xab], r[0xa4] & 1));
        }
        let (src, dst) = (self.surface_2d(sub, 0x8c), self.surface_2d(sub, 0x80));
        let wide = |i: usize| (r[i + 1] as i64) << 32 | r[i] as i64;
        let (mode, x0, y0, w, h) = (r[0x223], r[0x22c] as i32, r[0x22d] as i32, r[0x22e] as i32, r[0x22f] as i32);
        let (du, dv) = (wide(0x230), wide(0x232));
        let (mut sx, mut sy) = (wide(0x234), wide(0x236));
        if mode & 1 != 0 {
            // Corner origin: the source position is a pixel's corner, not its center.
            sx -= (du >> 33) << 32;
            sy -= (dv >> 33) << 32;
        }
        let from = [
            (sx >> 32) as i32,
            (sy >> 32) as i32,
            ((sx + du * w as i64) >> 32) as i32,
            ((sy + dv * h as i64) >> 32) as i32,
        ];
        let to = [x0, y0, x0 + w, y0 + h];
        if self.trace != 0 {
            eprintln!("[gpu] blit {src:x?} {from:?} to {dst:x?} {to:?} filter {}", mode >> 4 & 1);
        }
        renderer().as_mut().unwrap().blit(src, dst, from, to, mode >> 4 & 1 != 0);
    }

    /// The depth buffer (Zeta 0x3f8: address, format, tile mode; size 0x48a), if ZetaEnable
    /// (0x54e) is set.
    /// Layer `layer` of an array depth buffer is a surface of its own, a layer stride (0x3fc, in
    /// words) after the one before.
    fn depth_target(&self, sub: usize, layer: u32) -> Option<Surface> {
        let r = &self.regs[sub];
        if r[0x54e] & 1 == 0 {
            return None;
        }
        let (va, format, tile) = (va_of(r[0x3f8], r[0x3f9]), r[0x3fa], r[0x3fb]);
        let va = va + (layer as u64) * ((r[0x3fc] as u64) << 2);
        if tile >> 12 & 1 != 0 {
            fatal("a pitch-linear depth buffer is not implemented".into());
        }
        Some(Surface {
            va,
            width: r[0x48a],
            height: r[0x48b],
            format,
            depth: true,
            layout: Layout::Block(tile >> 4 & 0xf),
        })
    }

    /// ClearSurface (0x674): bit 0 depth, 1 stencil, 2-5 the color channels, 6-9 the render
    /// target, 10-25 the layer. Values: ClearColor (0x360-0x363, floats), ClearDepth (0x364),
    /// ClearStencil (0x368). With ClearControl's (0x43e) bit 8, only scissor 0 (0x380) is cleared.
    fn clear(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let layer = v >> 10 & 0xffff;
        let mut rect = [0, 0, u32::MAX, u32::MAX];
        if r[0x43e] >> 8 & 1 != 0 && r[0x380] & 1 != 0 {
            let (x0, x1, y0, y1) = (r[0x381] & 0xffff, r[0x381] >> 16, r[0x382] & 0xffff, r[0x382] >> 16);
            rect = [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)];
        }
        let channels = v >> 2 & 0xf;
        let color = (channels != 0).then(|| self.color_target(sub, (v >> 6 & 0xf) as usize, layer)).flatten();
        let depth = (v & 3 != 0).then(|| self.depth_target(sub, layer)).flatten();
        if self.trace != 0 || std::env::var_os("THESEUS_LIST_CLEARS").is_some() {
            let f = |i: usize| f32::from_bits(r[i]);
            eprintln!(
                "[gpu] clear {v:#x}: {color:x?} {depth:x?} rect {rect:?} values {:?} {} {}",
                [f(0x360), f(0x361), f(0x362), f(0x363)],
                f(0x364),
                r[0x368]
            );
        }
        if color.is_some() && channels != 0xf {
            fatal(format!("a clear of some color channels ({channels:#x}) is not implemented"));
        }
        let mut g = renderer();
        let rd = g.as_mut().unwrap();
        if let Some(target) = color {
            rd.clear_color(ColorClear { target, values: [r[0x360], r[0x361], r[0x362], r[0x363]], rect });
        }
        if let Some(target) = depth {
            rd.clear_depth(DepthClear {
                target,
                depth: (v & 1 != 0).then(|| f32::from_bits(r[0x364])),
                stencil: (v & 2 != 0).then_some(r[0x368] & 0xff),
                rect,
            });
        }
    }

    fn flush_instanced(&mut self, sub: usize) {
        if self.draw.instanced && self.draw.instances > 1 {
            let n = self.draw.instances;
            self.issue_draw(sub, n);
        }
        self.draw.instanced = false;
    }

    /// A draw: programs from ProgramRegion (0x582) plus each stage's offset (Pipeline 0x800 +
    /// 0x10 stage: bit 0 enabled, then the offset); render targets by RtControl (0x487).
    fn issue_draw(&mut self, sub: usize, instances: u32) {
        self.dump_draw(sub);
        let indexed = std::mem::take(&mut self.draw.indexed);
        let r = &self.regs[sub];
        for stage in [0, 2, 3, 4] {
            if r[0x800 + stage * 0x10] & 1 != 0 {
                fatal(format!("shader stage {stage} is not implemented"));
            }
        }
        let base = va_of(r[0x582], r[0x583]);
        let count = (r[0x487] & 0xf) as usize;
        let mut colors = [None; 8];
        if count > colors.len() {
            fatal(format!("a draw with {count} color targets"));
        }
        for (i, color) in colors[..count].iter_mut().enumerate() {
            if r[0x487] >> (4 + 3 * i) & 7 != i as u32 {
                fatal(format!("render target map {:#x} is not implemented", r[0x487]));
            }
            *color = self.color_target(sub, i, 0);
        }
        let draw = Draw {
            regs: r,
            colors: &colors[..count],
            depth: self.depth_target(sub, 0),
            vertex: base + r[0x811] as u64,
            fragment: (r[0x850] & 1 != 0).then(|| base + r[0x851] as u64),
            cbufs: [self.cbufs[0], self.cbufs[4]],
            indexed,
            instances,
            trace: self.trace != 0,
        };
        let mut g = renderer();
        let rd = g.as_mut().unwrap();
        for (host, len) in self.dirty.drain(..) {
            rd.written(host, len);
        }
        rd.draw(&draw);
    }

    /// With THESEUS_DUMP_SHADERS=<dir>, writes each new shader program a draw uses to
    /// `<dir>/<stage>-<offset>-<hash>.bin`: its 0x50-byte header and code up to the end marker.
    fn dump_draw(&mut self, sub: usize) {
        let Some(dir) = &self.dump else { return };
        let r = &self.regs[sub];
        let base = va_of(r[0x582], r[0x583]);
        for stage in 0..6 {
            let p = &r[0x800 + stage * 0x10..];
            if stage != 1 && p[0] & 1 == 0 {
                continue;
            }
            let code = read_program(base + p[1] as u64);
            let hash = code.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
            if self.dumped.insert(hash) {
                let path = dir.join(format!("{stage}-{:x}-{hash:016x}.bin", p[1]));
                std::fs::write(&path, &code).unwrap_or_else(|e| fatal(format!("{}: {e}", path.display())));
            }
        }
    }

    /// A compute launch (compute class method 0xaf): the launch descriptor at address << 8
    /// (registers 0xad) says the grid, the workgroup, the shared memory and the constant buffers.
    fn compute_launch(&mut self, sub: usize) {
        let r = &self.regs[sub];
        let q = crate::render::read_words::<64>((r[0xad] as u64) << 8);
        let program = va_of(r[0x582], r[0x583]) + q[8] as u64;
        let mut cbufs = [(0u64, 0u32); shader::CBUFS as usize];
        for (i, c) in cbufs.iter_mut().enumerate().take(8) {
            if q[20] >> i & 1 != 0 {
                *c = ((q[30 + 2 * i] as u64 & 0xff) << 32 | q[29 + 2 * i] as u64, q[30 + 2 * i] >> 15);
            }
        }
        if let Some(dir) = &self.dump {
            let code = read_code(program, 0);
            let hash = code.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
            if self.dumped.insert(hash) {
                let mut full = vec![0u8; 0x50];
                full.extend_from_slice(&code);
                let path = dir.join(format!("c-{:x}-{hash:016x}.bin", q[8]));
                std::fs::write(&path, &full).unwrap_or_else(|e| fatal(format!("{}: {e}", path.display())));
            }
        }
        let dispatch = Dispatch {
            regs: r,
            program,
            grid: [q[12] & 0x7fff_ffff, q[13] & 0xffff, q[13] >> 16],
            block: [q[18] >> 16, q[19] & 0xffff, q[19] >> 16],
            shared: q[17] & 0x3ffff,
            cbufs,
            linked: q[11] >> 30 & 1 != 0,
            trace: self.trace != 0,
        };
        let mut g = renderer();
        let rd = g.as_mut().unwrap();
        for (host, len) in self.dirty.drain(..) {
            rd.written(host, len);
        }
        rd.dispatch(&dispatch);
    }

    /// A method of the 3D engine from 0xe00: the even one starts a call of macro (m - 0xe00) / 2
    /// with its first parameter, the odd one adds parameters. The macro runs when the command
    /// list's method header that carried the last parameter ends.
    fn macro_method(&mut self, sub: usize, m: u32, v: u32, last: bool) {
        let index = ((m - MACRO_METHODS) / 2) as usize;
        match self.call {
            None if m & 1 == 0 => {
                self.call = Some((index, sub));
                self.params.clear();
                self.params.push(v);
            }
            Some((_, s)) if s == sub => self.params.push(v),
            _ => fatal(format!("macro method {m:#x} without a call in progress")),
        }
        if last {
            let (index, sub) = self.call.take().unwrap();
            // A shared handle: a macro that loads code changes a copy, not the running one.
            let mme = Arc::clone(&self.mme);
            let params = std::mem::take(&mut self.params);
            let r = mme.run(index, &params, &mut MacroEngine { s: self, sub });
            self.params = params;
            if let Err(e) = r {
                fatal(e);
            }
        }
    }

    fn engine_method(&mut self, sub: usize, m: u32, v: u32, last: bool) {
        let cls = self.cls[sub];
        if cls == CLASS_3D && m >= MACRO_METHODS {
            if self.trace > 1 {
                eprintln!("[gpu] {cls:x}.{m:x} = {v:#x}");
            }
            return self.macro_method(sub, m, v, last);
        }
        if m as usize >= NREGS {
            fatal(format!("method {m:#x} of class {cls:#x}"));
        }
        // An instanced draw is issued when it is complete, with the state it was made with: the
        // first method that is not part of it (the next draw's state) ends it.
        if cls == CLASS_3D && self.draw.instanced && !matches!(m, 0x585 | 0x586 | 0x5f8) {
            self.flush_instanced(sub);
        }
        self.regs[sub][m as usize] = v;
        if self.trace > 1 {
            eprintln!("[gpu] {cls:x}.{m:x} = {v:#x}");
        }
        match cls {
            CLASS_INLINE | CLASS_3D | CLASS_COMPUTE => match m {
                0x6c => self.inline_launch(sub, v),
                0xaf if cls == CLASS_COMPUTE => self.compute_launch(sub),
                0x6d => self.inline_data(sub, v),
                0x6c3 if cls != CLASS_INLINE => self.report(sub, v),
                0x45 if cls == CLASS_3D => Arc::make_mut(&mut self.mme).set_code_pointer(v),
                0x46 if cls == CLASS_3D => Arc::make_mut(&mut self.mme).load_code(v).unwrap_or_else(|e| fatal(e)),
                0x47 if cls == CLASS_3D => Arc::make_mut(&mut self.mme).set_start_pointer(v),
                0x48 if cls == CLASS_3D => Arc::make_mut(&mut self.mme).load_start(v).unwrap_or_else(|e| fatal(e)),
                0x8e4..=0x8f3 if cls == CLASS_3D => self.constant_upload(sub, v),
                0x585 | 0x586 | 0x5f8 | 0x674 if cls == CLASS_3D => self.draw_method(sub, m, v),
                0x57a..=0x57c | 0x4c0 | 0x485 | 0x486 | 0x5f9..=0x5fe if cls == CLASS_3D => {
                    fatal(format!("3D draw method {m:#x} is not implemented"))
                }
                // Firmware call 4: on the console a blob that sets registers by its parameters;
                // here only its completion, scratch register 0 (0xd00) becoming 1, which macros
                // wait for.
                0x8c4 if cls == CLASS_3D => self.regs[sub][0xd00] = 1,
                0x904..=0x924 if cls == CLASS_3D && m & 7 == 4 => self.bind_cbuf(sub, (m as usize - 0x900) / 8, v),
                _ => {}
            },
            CLASS_DMA => {
                if m == 0xc0 {
                    self.dma_launch(sub, v)
                }
            }
            CLASS_2D => {
                if m == 0x237 {
                    self.blit(sub)
                }
            }
            _ => fatal(format!("method {m:#x} on subchannel {sub}, which has class {cls:#x}")),
        }
    }

    fn method(&mut self, sub: usize, m: u32, v: u32, last: bool) {
        if m < 0x40 { self.host_method(sub, m, v) } else { self.engine_method(sub, m, v, last) }
    }

    fn run_list(&mut self, w: &[u32]) {
        let mut i = 0;
        while i < w.len() {
            let h = w[i];
            i += 1;
            let (m, sub, count, mode) = (h & 0x1fff, (h >> 13 & 7) as usize, (h >> 16 & 0x1fff) as usize, h >> 29);
            if count > w.len() - i && mode != 4 && mode != 0 {
                fatal("a command list method runs past its end".into());
            }
            match mode {
                // Tertiary operations: subdevice masks (one GPU here); nothing else is in use.
                0 if h >> 16 & 3 != 0 || h == 0 => {}
                1 => {
                    // incrementing
                    for j in 0..count {
                        self.method(sub, m + j as u32, w[i + j], j + 1 == count);
                    }
                    i += count;
                }
                3 => {
                    // non-incrementing
                    for j in 0..count {
                        self.method(sub, m, w[i + j], j + 1 == count);
                    }
                    i += count;
                }
                4 => self.method(sub, m, count as u32, true), // immediate: the count is the value
                5 => {
                    // increment once
                    for j in 0..count {
                        self.method(sub, if j > 0 { m + 1 } else { m }, w[i + j], j + 1 == count);
                    }
                    i += count;
                }
                7 => return, // the end of the segment
                _ => fatal(format!("command list header {h:#x} is not implemented")),
            }
        }
    }
}

/// The 3D engine as a macro sees it: its registers, and its methods, which run as if from a
/// command list (one value each).
struct MacroEngine<'a> {
    s: &'a mut State,
    sub: usize,
}

impl mme::Engine for MacroEngine<'_> {
    fn read(&mut self, m: u32) -> u32 {
        self.s.regs[self.sub][m as usize]
    }

    fn call(&mut self, m: u32, v: u32) {
        if m >= MACRO_METHODS {
            fatal(format!("a macro calls macro method {m:#x}"));
        }
        if self.s.trace > 1 {
            eprint!("[gpu] (macro) ");
        }
        self.s.engine_method(self.sub, m, v, true);
    }
}

/// Holds nvdrv's GPU page table still (`gpu_maps_read`) while it lives.
struct MapsRead;

impl MapsRead {
    fn new() -> MapsRead {
        // SAFETY: nvdrv's lock; dropped below.
        unsafe { gpu_maps_read(1) };
        MapsRead
    }
}

impl Drop for MapsRead {
    fn drop(&mut self) {
        // SAFETY: taken in new.
        unsafe { gpu_maps_read(0) };
    }
}

/// A submission waiting for the GPU thread: its GPFIFO entries and the syncpoint increments
/// reached once its work is done.
struct Job {
    entries: Vec<u64>,
    syncpt: u32,
    inc: u32,
}

/// Submissions not yet run, oldest first, and how many were queued and run since boot.
struct Queue {
    jobs: std::collections::VecDeque<Job>,
    queued: u64,
    run: u64,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue { jobs: std::collections::VecDeque::new(), queued: 0, run: 0 });
static QUEUE_MOVED: Condvar = Condvar::new();

/// Submissions the guest may queue ahead of the GPU thread before a submission waits, like a
/// full GPFIFO.
const QUEUE_DEPTH: usize = 256;

fn queue() -> std::sync::MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Queues a submission for the GPU thread (see horizon.h). An entry: bits 2-39 the list's GPU
/// address, 42-62 its length in words; a length of 0 is a control entry (no list).
///
/// # Safety
/// `entries` points to `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpu_queue(entries: *const u64, n: u32, syncpt: u32, inc: u32) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        std::thread::Builder::new()
            .name("gpu".into())
            .spawn(gpu_thread)
            .unwrap_or_else(|e| fatal(format!("the GPU thread: {e}")));
    });
    // SAFETY: the caller's entries.
    let entries = unsafe { std::slice::from_raw_parts(entries, n as usize) }.to_vec();
    let mut q = queue();
    while q.jobs.len() >= QUEUE_DEPTH {
        q = QUEUE_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
    }
    q.jobs.push_back(Job { entries, syncpt, inc });
    q.queued += 1;
    QUEUE_MOVED.notify_all();
}

/// How many submissions were queued since boot.
#[unsafe(no_mangle)]
pub extern "C" fn gpu_queued() -> u64 {
    queue().queued
}

/// Waits until the GPU thread has run the first `n` submissions (their work is recorded for the
/// host GPU, not necessarily done).
#[unsafe(no_mangle)]
pub extern "C" fn gpu_wait_run(n: u64) {
    let mut q = queue();
    while q.run < n {
        q = QUEUE_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// Runs submissions in order as they are queued, each with the GPU page table held still, and
/// hands its syncpoint increments to the work it recorded.
fn gpu_thread() {
    loop {
        let job = {
            let mut q = queue();
            while q.jobs.is_empty() {
                q = QUEUE_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.jobs.pop_front().unwrap()
        };
        {
            let _maps = MapsRead::new();
            run_submission(&job.entries);
        }
        if job.inc != 0 {
            complete(render::Done::Syncpt(job.syncpt, job.inc));
        }
        queue().run += 1;
        QUEUE_MOVED.notify_all();
    }
}

/// Runs a submission's GPFIFO entries.
fn run_submission(entries: &[u64]) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(State::new);
    for &e in entries {
        let va = e & 0xff_ffff_fffc;
        let words = (e >> 42 & 0x1f_ffff) as usize;
        if s.trace != 0 {
            eprintln!("[gpu] list {va:#x}, {words} words");
        }
        if words == 0 {
            continue;
        }
        // SAFETY: the list is mapped guest memory; the guest does not change a submitted list before its fence.
        let list = unsafe { std::slice::from_raw_parts(translate(va, words as u64 * 4) as *const u32, words) };
        s.run_list(list);
    }
    s.dirty.clear();
    if let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.end_guest_submission();
    }
}
