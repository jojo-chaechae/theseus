//! The GPU's command processor. A submission is a list of GPFIFO entries, each naming a command
//! list (pushbuffer) in GPU memory. A command list is a stream of method calls: a header word
//!   bits 0-12 method, 13-15 subchannel, 16-28 count (or immediate data), 29-31 mode
//! followed by the values. Methods below 0x40 go to the channel itself (binding classes to
//! subchannels, semaphores, syncpoints); the rest go to the engine bound to the subchannel.
//!
//! The 3D engine's methods from 0xe00 call macros ([`switch1_gpu::mme`]); what a macro sends
//! runs like any other method. What runs besides: semaphore releases and reports (the CPU polls
//! them), inline-to-memory uploads and pitch-linear copies. Drawing, compute and every other
//! engine method only set registers; the work they start is not done (docs/dev/debt.md).

use std::ffi::{CString, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;
use switch1_gpu::mme::{self, Mme};

unsafe extern "C" {
    fn gpu_translate(va: u64, size: u64) -> *mut c_void;
    fn rt_fatal(fmt: *const c_char, ...) -> !;
}

fn fatal(m: String) -> ! {
    let m = CString::new(m.replace('\0', "?")).unwrap();
    // SAFETY: a format and a C string.
    unsafe { rt_fatal(c"switch1: gpu: %s".as_ptr(), m.as_ptr()) }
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
    mme: Mme,
    /// A macro call collecting its parameters: the macro, its subchannel and the parameters.
    call: Option<(usize, usize, Vec<u32>)>,
    draw: DrawState,
    dump: Option<std::path::PathBuf>,
    dumped: std::collections::HashSet<u64>,
    trace: u32,
}

#[derive(Default)]
struct DrawState {
    indexed: bool,
    instanced: bool,
    instances: u32,
}

/// A shader program: its header and code, up to the branch to itself that ends it (at most 1 MiB).
fn read_program(va: u64) -> Vec<u8> {
    const SELF_BRANCH: [u64; 2] = [0xe240_0fff_ff87_000f, 0xe240_0fff_ff07_000f];
    let mut out = Vec::new();
    while out.len() < 1 << 20 {
        // SAFETY: mapped guest memory (an unmapped page stops the program).
        let block = unsafe { std::slice::from_raw_parts(translate(va + out.len() as u64, 0x100), 0x100) };
        for w in block.chunks(8) {
            out.extend_from_slice(w);
            if out.len() > 0x50 && SELF_BRANCH.contains(&u64::from_le_bytes(w.try_into().unwrap())) {
                return out;
            }
        }
    }
    fatal(format!("a shader program at {va:#x} has no end within 1 MiB"))
}

// The state is only touched with the lock held (and nvdrv's, around submissions).
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// GPU timestamps count at 19.2 MHz.
fn gpu_ticks() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let ns = START.get_or_init(Instant::now).elapsed().as_nanos() as u64;
    ns / 625 * 12
}

fn va_of(hi: u32, lo: u32) -> u64 {
    ((hi & 0xff) as u64) << 32 | lo as u64
}

fn translate(va: u64, size: u64) -> *mut u8 {
    // SAFETY: nvdrv's page table lookup; an unmapped range stops the program.
    unsafe { gpu_translate(va, size) as *mut u8 }
}

fn read_u32(va: u64) -> u32 {
    // SAFETY: four bytes of mapped, aligned guest memory.
    unsafe { (*(translate(va, 4) as *const AtomicU32)).load(Ordering::Acquire) }
}

fn write_u32(va: u64, v: u32) {
    // SAFETY: as above.
    unsafe { (*(translate(va, 4) as *const AtomicU32)).store(v, Ordering::Release) }
}

/// A four-word semaphore or report: the value, then the timestamp; the value goes last.
fn write_long(va: u64, v: u64) {
    let p = translate(va, 16) as *const AtomicU64;
    // SAFETY: sixteen bytes of mapped, aligned guest memory.
    unsafe {
        (*p.add(1)).store(gpu_ticks(), Ordering::Relaxed);
        (*p).store(v, Ordering::Release);
    }
}

/// The GPU waits for memory the CPU has not written yet: nothing would ever write it, since the
/// work runs inside the submission.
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
            mme: Mme::default(),
            call: None,
            draw: DrawState::default(),
            dump: std::env::var_os("THESEUS_DUMP_SHADERS").map(std::path::PathBuf::from),
            dumped: Default::default(),
            trace,
        }
    }

    fn host_method(&mut self, sub: usize, m: u32, v: u32) {
        self.host[m as usize] = v;
        match m {
            0x00 => self.cls[sub] = v & 0xffff, // BindObject: the class on this subchannel
            0x07 => {
                // SemaphoreOperation: on SemaphoreAddressHigh/Low (4/5), payload (6)
                let va = va_of(self.host[4], self.host[5]);
                let (payload, op) = (self.host[6], v & 0x1f);
                if op == 2 {
                    // release
                    if v >> 24 & 1 != 0 {
                        write_u32(va, payload)
                    } else {
                        write_long(va, payload as u64)
                    }
                    return;
                }
                let have = read_u32(va);
                match op {
                    1 if have == payload => {}                          // acquire equal
                    4 if (have.wrapping_sub(payload) as i32) >= 0 => {} // acquire greater or equal
                    8 if have & payload != 0 => {}                      // acquire and
                    1 | 4 | 8 => stuck_acquire("a channel semaphore acquire", va, payload, have),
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
        let put = |value: u64| if short { write_u32(va, value as u32) } else { write_long(va, value) };
        match v & 3 {
            0 => put(payload as u64),
            1 => {
                let have = read_u32(va);
                if have != payload {
                    stuck_acquire("a report semaphore acquire", va, payload, have);
                }
            }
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
            for i in 0..lines as u64 {
                if len != 0 {
                    let s = translate(src + i * r[0x104] as u64, len);
                    let d = translate(dst + i * r[0x105] as u64, len);
                    // SAFETY: both ranges are mapped; they may overlap.
                    unsafe { std::ptr::copy(s, d, len as usize) };
                }
            }
        } else if self.trace != 0 {
            eprintln!("[gpu] copy with a block-linear side dropped ({v:#x})");
        }
        let sva = va_of(r[0x90], r[0x91]);
        match v >> 3 & 3 {
            1 => write_u32(sva, r[0x92]),
            2 => write_long(sva, r[0x92] as u64),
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
        write_u32(va_of(r[0x8e1], r[0x8e2]) + offset as u64, v);
        r[0x8e3] = offset + 4;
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
            _ => self.dump_draw(sub, "clear"),
        }
    }

    fn flush_instanced(&mut self, sub: usize) {
        if self.draw.instanced && self.draw.instances > 1 {
            let n = self.draw.instances;
            self.issue_draw(sub, n);
        }
        self.draw.instanced = false;
    }

    fn issue_draw(&mut self, sub: usize, instances: u32) {
        let _ = instances;
        self.dump_draw(sub, if self.draw.indexed { "indexed" } else { "arrays" });
        self.draw.indexed = false;
    }

    /// With THESEUS_DUMP_SHADERS=<dir>, writes each new shader program a draw uses to
    /// `<dir>/<stage>-<hash>.bin`: its 0x50-byte header and code up to the end marker.
    fn dump_draw(&mut self, sub: usize, what: &str) {
        let Some(dir) = &self.dump else { return };
        if what == "clear" {
            return;
        }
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
                let path = dir.join(format!("{stage}-{hash:016x}.bin"));
                std::fs::write(&path, &code).unwrap_or_else(|e| fatal(format!("{}: {e}", path.display())));
            }
        }
    }

    /// A method of the 3D engine from 0xe00: the even one starts a call of macro (m - 0xe00) / 2
    /// with its first parameter, the odd one adds parameters. The macro runs when the command
    /// list's method header that carried the last parameter ends.
    fn macro_method(&mut self, sub: usize, m: u32, v: u32, last: bool) {
        let index = ((m - MACRO_METHODS) / 2) as usize;
        match &mut self.call {
            None if m & 1 == 0 => self.call = Some((index, sub, vec![v])),
            Some((_, s, params)) if *s == sub => params.push(v),
            _ => fatal(format!("macro method {m:#x} without a call in progress")),
        }
        if last {
            let (index, sub, params) = self.call.take().unwrap();
            let mme = std::mem::take(&mut self.mme);
            let r = mme.run(index, &params, &mut MacroEngine { s: self, sub });
            self.mme = mme;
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
        self.regs[sub][m as usize] = v;
        if self.trace > 1 {
            eprintln!("[gpu] {cls:x}.{m:x} = {v:#x}");
        }
        match cls {
            CLASS_INLINE | CLASS_3D | CLASS_COMPUTE => match m {
                0x6c => self.inline_launch(sub, v),
                0x6d => self.inline_data(sub, v),
                0x6c3 if cls != CLASS_INLINE => self.report(sub, v),
                0x45 if cls == CLASS_3D => self.mme.set_code_pointer(v),
                0x46 if cls == CLASS_3D => self.mme.load_code(v).unwrap_or_else(|e| fatal(e)),
                0x47 if cls == CLASS_3D => self.mme.set_start_pointer(v),
                0x48 if cls == CLASS_3D => self.mme.load_start(v).unwrap_or_else(|e| fatal(e)),
                0x8e4..=0x8f3 if cls == CLASS_3D => self.constant_upload(sub, v),
                0x585 | 0x586 | 0x5f8 | 0x674 if cls == CLASS_3D => self.draw_method(sub, m, v),
                0x57a..=0x57c | 0x4c0 | 0x485 | 0x486 | 0x5f9..=0x5fe if cls == CLASS_3D => {
                    fatal(format!("3D draw method {m:#x} is not implemented"))
                }
                // Firmware call 4: on the console a blob that sets registers by its parameters;
                // here only its completion, scratch register 0 (0xd00) becoming 1, which macros
                // wait for.
                0x8c4 if cls == CLASS_3D => self.regs[sub][0xd00] = 1,
                _ => {}
            },
            CLASS_DMA => {
                if m == 0xc0 {
                    self.dma_launch(sub, v)
                }
            }
            CLASS_2D => {}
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

/// Runs a submission's GPFIFO entries, with nvdrv's lock held. An entry: bits 2-39 the list's
/// GPU address, 42-62 its length in words; a length of 0 is a control entry (no list).
///
/// # Safety
/// `entries` points to `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpu_submit(entries: *const u64, n: u32) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(State::new);
    // SAFETY: the caller's entries.
    for &e in unsafe { std::slice::from_raw_parts(entries, n as usize) } {
        let va = e & 0xff_ffff_fffc;
        let words = (e >> 42 & 0x1f_ffff) as usize;
        if s.trace != 0 {
            eprintln!("[gpu] list {va:#x}, {words} words");
        }
        if words == 0 {
            continue;
        }
        // SAFETY: the list is mapped guest memory; the guest does not change a submitted list.
        let list = unsafe { std::slice::from_raw_parts(translate(va, words as u64 * 4) as *const u32, words) };
        s.run_list(list);
    }
}
