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
//!
//! Decoding runs on the GPU thread; the work runs on the render thread ([`crate::replay`]), which
//! the decoder sends register changes and operations to in order. Only a semaphore acquire waits
//! for the render thread to catch up.

use crate::render::{self, Renderer};
use crate::replay::{self, Batch, Op};
use std::ffi::{CString, c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use switch1_gpu::mme::{self, Mme};

unsafe extern "C" {
    fn gpu_translate(va: u64, size: u64) -> *mut c_void;
    fn gpu_mapped(va: u64, size: u64) -> u64;
    fn gpu_mapping(va: u64, out: *mut [u64; 3]) -> i32;
    fn gpu_maps_read(lock: i32);
    static gpu_maps_generation: std::sync::atomic::AtomicU64;
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

pub(crate) fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: gpu: %s".as_ptr(), m.as_ptr()) }
}

/// The renderer, made on first use. Taken after [`STATE`] when both are.
static RENDER: Mutex<Option<Renderer>> = Mutex::new(None);

#[cfg(not(feature = "renderer"))]
pub(crate) fn renderer() -> std::sync::MutexGuard<'static, Option<Renderer>> {
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    r.get_or_insert_with(Renderer::default);
    r
}

#[cfg(feature = "renderer")]
pub(crate) fn renderer() -> std::sync::MutexGuard<'static, Option<Renderer>> {
    let t = crate::perf::start();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    crate::perf::since(&crate::perf::RENDER_LOCK_NS, t);
    if r.is_none() {
        let new = Renderer::new(crate::host_gpu());
        let c = new.completion();
        std::thread::Builder::new()
            .name("gpu completion".into())
            .spawn(move || {
                c.run(|f| {
                    let t = crate::perf::start();
                    let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
                    crate::perf::since(&crate::perf::RETIRE_LOCK_NS, t);
                    if let Some(r) = guard.as_mut() {
                        let t = crate::perf::start();
                        f(r);
                        crate::perf::since(&crate::perf::RETIRE_NS, t);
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

#[cfg(feature = "renderer")]
/// Runs `f` with the image (see [`Renderer::frame`]) holding `area` of the frame at host address
/// `host`, if the GPU has it and memory does not. The image lives until `f` returns.
pub fn with_frame<R>(host: usize, area: [u32; 4], f: impl FnOnce(vulkan::ash::vk::Image) -> R) -> Option<R> {
    let _maps = MapsRead::new();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    let image = r.as_mut()?.frame(host, area)?;
    Some(f(image))
}

#[cfg(all(feature = "renderer", not(feature = "host")))]
/// Reads `area` directly from a newer GPU color target into `out` (skipping guest swizzle/deswizzle).
pub fn read_frame(host: usize, area: [u32; 4], flip_v: bool, out: &mut Vec<u8>) -> bool {
    let _maps = MapsRead::new();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    r.as_mut().is_some_and(|r| r.read_frame(host, area, flip_v, out))
}

#[cfg(all(feature = "renderer", not(feature = "host")))]
/// Presents `area` of a newer GPU color target directly through the display swapchain.
pub fn present_frame(host: usize, area: [u32; 4], flip_v: bool) -> bool {
    let _maps = MapsRead::new();
    let t = crate::perf::start();
    let mut r = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    crate::perf::since(&crate::perf::PRESENT_LOCK_NS, t);
    r.as_mut().is_some_and(|r| r.present_frame(host, area, flip_v))
}

#[cfg(all(feature = "renderer", not(feature = "host")))]
/// Uploads CPU RGBA8 pixels and presents them through the display swapchain.
pub fn present_pixels(pixels: &[u8], width: u32, height: u32) -> bool {
    let _maps = MapsRead::new();
    let mut r = renderer();
    r.as_mut().is_some_and(|r| r.present_pixels(pixels, width, height))
}

/// Lets the guest see `d` (a semaphore or report written, a syncpoint increment reached) once the
/// work before it is done: now, or from the completion thread.
pub(crate) fn complete(d: render::Done) {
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
pub(crate) fn settle(host: *mut u8, size: usize) {
    if let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.settle(host as usize, size);
    }
}

#[cfg(feature = "renderer")]
use crate::host::read_in_flight;
#[cfg(not(feature = "renderer"))]
fn read_in_flight(_host: usize, _size: usize) -> bool {
    false
}

/// Waits for queued work that reads the `size` bytes at `host` in place before the GPU's work
/// being decoded changes them.
pub(crate) fn before_write(host: *mut u8, size: usize) {
    if size != 0
        && read_in_flight(host as usize, size)
        && let Some(r) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        r.before_write(host as usize, size);
    }
}

/// A word written when the work before it is done.
pub(crate) fn release_u32(va: u64, v: u32) {
    complete(render::Done::Word(translate(va, 4) as usize, v));
}

/// A four-word semaphore or report (value, then timestamp) written when the work before it is done.
pub(crate) fn release_long(va: u64, v: u64) {
    complete(render::Done::Long(translate(va, 16) as usize, v));
}

/// A semaphore acquire, once the render thread has run what was decoded before it: `ok` on what
/// memory holds. If it fails, waits for the GPU's work (a release among it may be what it waits
/// for), then for the CPU, which runs on meanwhile.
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

pub(crate) const NREGS: usize = 0x1000;
const MACRO_METHODS: u32 = 0xe00;

struct State {
    cls: [u32; 8],
    /// The register file of each subchannel's engine, by method number.
    regs: Vec<[u32; NREGS]>,
    /// The registers changed since the render thread was last sent them, one bit each.
    changed: Vec<[u64; NREGS / 64]>,
    host: [u32; 0x40],
    /// An inline-to-memory upload in progress: the GPU address of the next word, bytes left.
    upload_va: u64,
    upload_left: u32,
    upload_sub: usize,
    mme: Arc<Mme>,
    /// A macro call collecting its parameters: the macro and its subchannel; the parameters.
    call: Option<(usize, usize)>,
    params: Vec<u32>,
    draw: DrawState,
    trace: u32,
    /// The operations decoded and not yet sent to the render thread ([`crate::replay`]).
    out: Batch,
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
        let end = block
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
            .position(|(i, w)| at + i * 8 + 8 > header && SELF_BRANCH.contains(&u64::from_le_bytes(*w)));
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

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// GPU timestamps count at 19.2 MHz.
pub(crate) fn gpu_ticks() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let ns = START.get_or_init(Instant::now).elapsed().as_nanos() as u64;
    ns / 625 * 12
}

pub(crate) fn va_of(hi: u32, lo: u32) -> u64 {
    ((hi & 0xff) as u64) << 32 | lo as u64
}

pub(crate) fn translate(va: u64, size: u64) -> *mut u8 {
    // SAFETY: nvdrv's page table lookup; an unmapped range stops the program.
    unsafe { gpu_translate(va, size) as *mut u8 }
}

/// Changes whenever the GPU page table does; while it holds, translations do too.
pub(crate) fn maps_generation() -> u64 {
    // SAFETY: nvdrv's counter, only changed atomically.
    unsafe { gpu_maps_generation.load(Ordering::Relaxed) }
}

/// The mapping that holds `va`: GPU start, GPU end, host start.
pub(crate) fn mapping(va: u64) -> Option<[u64; 3]> {
    let mut out = [0; 3];
    // SAFETY: nvdrv's page table lookup into a local.
    (unsafe { gpu_mapping(va, &mut out) } != 0).then_some(out)
}

/// The GPU mappings found last, by 64 KiB block, kept while the page table is unchanged, so the
/// render thread's lookups of the same few buffers stay out of nvdrv.
pub(crate) struct Mappings {
    maps: u64,
    recent: Box<[[u64; 3]; 256]>,
}

impl Default for Mappings {
    fn default() -> Mappings {
        Mappings { maps: u64::MAX, recent: Box::new([[0; 3]; 256]) }
    }
}

impl Mappings {
    /// Where `va` is in host memory, and how much of `size` bytes from there is mapped in one
    /// piece (0: `va` is unmapped, and the address is meaningless).
    pub(crate) fn span(&mut self, va: u64, size: u64) -> (usize, u64) {
        let maps = maps_generation();
        if maps != self.maps {
            self.maps = maps;
            self.recent.fill([0; 3]);
        }
        let slot = &mut self.recent[(va >> 16) as usize & 255];
        if !(slot[0] <= va && va < slot[1]) {
            let Some(m) = mapping(va) else { return (0, 0) };
            *slot = m;
        }
        ((slot[2] + (va - slot[0])) as usize, size.min(slot[1] - va))
    }
}

/// How much of `size` bytes at `va` is mapped, in one piece from `va`.
pub(crate) fn mapped(va: u64, size: u64) -> u64 {
    // SAFETY: nvdrv's page table lookup.
    unsafe { gpu_mapped(va, size) }
}

fn read_u32(va: u64) -> u32 {
    let _maps = MapsRead::new();
    // SAFETY: four bytes of mapped, aligned guest memory.
    unsafe { (*(translate(va, 4) as *const AtomicU32)).load(Ordering::Acquire) }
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
            changed: vec![[0; NREGS / 64]; 8],
            host: [0; 0x40],
            upload_va: 0,
            upload_left: 0,
            upload_sub: 0,
            mme: Arc::default(),
            call: None,
            params: Vec::new(),
            draw: DrawState::default(),
            trace,
            out: Batch::default(),
        }
    }

    fn set(&mut self, sub: usize, m: usize, v: u32) {
        self.regs[sub][m] = v;
        self.changed[sub][m / 64] |= 1 << (m % 64);
    }

    /// Queues `op` for the render thread, sending the batch when it is full.
    fn emit(&mut self, op: Op) {
        self.out.ops.push(op);
        self.send_full();
    }

    fn send_full(&mut self) {
        if self.out.ops.len() >= 1024 || self.out.bytes.len() >= 1 << 20 {
            replay::send(&mut self.out);
        }
    }

    /// Queues `op`, which reads the registers of subchannel `sub`, after their changes.
    fn emit_with_regs(&mut self, sub: usize, op: Op) {
        let start = self.out.regs.len() as u32;
        for (w, bits) in self.changed[sub].iter_mut().enumerate() {
            let mut b = std::mem::take(bits);
            while b != 0 {
                let m = w * 64 + b.trailing_zeros() as usize;
                self.out.regs.push((m as u16, self.regs[sub][m]));
                b &= b - 1;
            }
        }
        let end = self.out.regs.len() as u32;
        if end != start {
            self.out.ops.push(Op::Regs { sub: sub as u8, start, end });
        }
        self.emit(op);
    }

    /// Sends what was decoded and waits until the render thread has run it.
    fn sync(&mut self) {
        if !self.out.ops.is_empty() {
            replay::send(&mut self.out);
        }
        replay::wait_run();
    }

    fn release(&mut self, va: u64, value: u64, long: bool) {
        self.emit(Op::Release { va, value, long });
    }

    /// BindGroups' ConstantBuffer (0x904 + 8 g, stage g): bit 0 valid, 4-8 the slot. The buffer
    /// is the one ConstantBufferSize/Address (0x8e0-0x8e2) select.
    fn bind_cbuf(&mut self, sub: usize, g: usize, v: u32) {
        let r = &self.regs[sub];
        let slot = (v >> 4 & 0x1f) as usize;
        if slot >= 18 {
            fatal(format!("constant buffer slot {slot}"));
        }
        let (va, size) = if v & 1 != 0 { (va_of(r[0x8e1], r[0x8e2]), r[0x8e0]) } else { (0, 0) };
        self.emit(Op::Cbuf { stage: g as u8, slot: slot as u8, va, size });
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
                if op == 2 {
                    return self.release(va, payload as u64, v >> 24 & 1 == 0);
                }
                self.sync();
                match op {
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
        if bytes != 0 && mapped(dst, bytes) != bytes {
            fatal(format!("an inline upload of {bytes:#x} bytes to {dst:#x}, which is not mapped"));
        }
        self.upload_va = dst;
        self.upload_left = bytes as u32;
        self.upload_sub = sub;
    }

    fn inline_data(&mut self, sub: usize, v: u32) {
        if self.upload_left == 0 || self.upload_sub != sub {
            fatal("inline data without an upload".into());
        }
        let n = self.upload_left.min(4) as usize;
        self.out.write(self.upload_va, &v.to_le_bytes()[..n]);
        self.upload_va += n as u64;
        self.upload_left -= n as u32;
        self.send_full();
    }

    /// 3D and compute ReportSemaphore (0x6c0-0x6c3): address, payload, then the operation:
    /// bits 0-1 release, acquire, report counter, trap; 28 one word instead of value + timestamp.
    fn report(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let va = va_of(r[0x6c0], r[0x6c1]);
        let payload = r[0x6c2];
        let long = v >> 28 & 1 == 0;
        match v & 3 {
            0 => self.release(va, payload as u64, long),
            1 => {
                self.sync();
                acquire("a report semaphore acquire", va, payload, |have| have == payload)
            }
            // Report counter: bits 23-27 which. 0 is the payload; nothing is drawn, so every count
            // is 0.
            2 => self.release(va, if v >> 23 & 0x1f == 0 { payload as u64 } else { 0 }, long),
            _ => fatal(format!("report operation {v:#x} is not implemented")),
        }
    }

    /// ConstantBufferData (0x8e4-0x8f3): a word written to the constant buffer selected by
    /// ConstantBufferSize/Address (0x8e0-0x8e2) at ConstantBufferOffset (0x8e3), which moves on.
    fn constant_upload(&mut self, sub: usize, v: u32) {
        let r = &self.regs[sub];
        let (size, offset) = (r[0x8e0], r[0x8e3]);
        if offset + 4 > size {
            fatal(format!("a constant buffer upload at {offset:#x} past its size {size:#x}"));
        }
        let va = va_of(r[0x8e1], r[0x8e2]) + offset as u64;
        self.set(sub, 0x8e3, offset + 4);
        self.out.write(va, &v.to_le_bytes());
        self.send_full();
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
            _ => self.emit_with_regs(sub, Op::Clear { sub: sub as u8, v }),
        }
    }

    /// A draw of `instances` instances with the state the registers hold.
    fn issue_draw(&mut self, sub: usize, instances: u32) {
        let indexed = std::mem::take(&mut self.draw.indexed);
        self.emit_with_regs(sub, Op::Draw { sub: sub as u8, indexed, instances });
    }

    fn flush_instanced(&mut self, sub: usize) {
        if self.draw.instanced && self.draw.instances > 1 {
            let n = self.draw.instances;
            self.issue_draw(sub, n);
        }
        self.draw.instanced = false;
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
        self.set(sub, m as usize, v);
        if self.trace > 1 {
            eprintln!("[gpu] {cls:x}.{m:x} = {v:#x}");
        }
        match cls {
            CLASS_INLINE | CLASS_3D | CLASS_COMPUTE => match m {
                0x6c => self.inline_launch(sub, v),
                0xaf if cls == CLASS_COMPUTE => self.emit_with_regs(sub, Op::Compute { sub: sub as u8 }),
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
                0x8c4 if cls == CLASS_3D => self.set(sub, 0xd00, 1),
                0x904..=0x924 if cls == CLASS_3D && m & 7 == 4 => self.bind_cbuf(sub, (m as usize - 0x900) / 8, v),
                _ => {}
            },
            CLASS_DMA => {
                if m == 0xc0 {
                    self.emit_with_regs(sub, Op::Dma { sub: sub as u8, v })
                }
            }
            CLASS_2D => {
                if m == 0x237 {
                    self.emit_with_regs(sub, Op::Blit { sub: sub as u8 })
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
pub(crate) struct MapsRead;

impl MapsRead {
    pub(crate) fn new() -> MapsRead {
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
    #[cfg(feature = "renderer")]
    let t = crate::perf::start();
    let mut q = queue();
    while q.run < n {
        q = QUEUE_MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
    }
    #[cfg(feature = "renderer")]
    crate::perf::since(&crate::perf::DISPLAY_WAIT_NS, t);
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
        #[cfg(feature = "renderer")]
        let t = crate::perf::start();
        run_submission(&job);
        #[cfg(feature = "renderer")]
        crate::perf::since(&crate::perf::DECODE_NS, t);
    }
}

/// The render thread has run a submission's work (recorded it for the host GPU).
pub(crate) fn submission_run() {
    queue().run += 1;
    QUEUE_MOVED.notify_all();
}

/// Decodes a submission's GPFIFO entries and sends what they do to the render thread, ending with
/// the submission's syncpoint increments.
fn run_submission(job: &Job) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(State::new);
    for &e in &job.entries {
        let va = e & 0xff_ffff_fffc;
        let words = (e >> 42 & 0x1f_ffff) as usize;
        if s.trace != 0 {
            eprintln!("[gpu] list {va:#x}, {words} words");
        }
        if words == 0 {
            continue;
        }
        // SAFETY: the list is mapped guest memory; the guest does not change a submitted list before its fence.
        let list = unsafe {
            let _maps = MapsRead::new();
            std::slice::from_raw_parts(translate(va, words as u64 * 4) as *const u32, words)
        };
        s.run_list(list);
    }
    s.out.ops.push(Op::End { syncpt: job.syncpt, inc: job.inc });
    replay::send(&mut s.out);
}
