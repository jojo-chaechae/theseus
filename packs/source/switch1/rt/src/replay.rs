//! The GPU's render side: the GPU thread's decoder ([`crate::gpu`]) sends what it decoded here as
//! a stream of operations in batches, and the render thread runs them in order. It keeps its own
//! copy of the engines' registers, brought up to date by the stream before each operation that
//! reads them, and does all the work that touches guest memory or the host GPU: draws, compute
//! launches, clears, blits, copies, memory writes and releases. A submission ends with its
//! syncpoint increments, handed to the work it recorded.

use crate::gpu::{
    MapsRead, NREGS, before_write, complete, fatal, read_code, read_program, release_long, release_u32, renderer,
    settle, submission_run, translate, va_of,
};
use crate::render::{self, ColorClear, DepthClear, Dispatch, Draw, Layout, Surface};
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use switch1_gpu::shader;

/// An operation of the stream. Ranges index the batch's `regs` or `bytes`.
pub(crate) enum Op {
    /// Registers of a subchannel's engine: (method, value) pairs.
    Regs {
        sub: u8,
        start: u32,
        end: u32,
    },
    /// A constant buffer bound to a stage's slot: address and size (0: unbound).
    Cbuf {
        stage: u8,
        slot: u8,
        va: u64,
        size: u32,
    },
    Draw {
        sub: u8,
        indexed: bool,
        instances: u32,
    },
    /// Compute LaunchDma (0xaf).
    Compute {
        sub: u8,
    },
    /// ClearSurface (0x674).
    Clear {
        sub: u8,
        v: u32,
    },
    /// The 2D engine's blit (0x237).
    Blit {
        sub: u8,
    },
    /// The copy engine's LaunchDma (0xc0).
    Dma {
        sub: u8,
        v: u32,
    },
    /// Bytes written to guest memory at a GPU address (inline and constant buffer uploads).
    Write {
        va: u64,
        start: u32,
        end: u32,
    },
    /// A semaphore or report written once the work before it is done.
    Release {
        va: u64,
        value: u64,
        long: bool,
    },
    /// A submission ends: its syncpoint increments.
    End {
        syncpt: u32,
        inc: u32,
    },
}

/// Operations and the data they index.
#[derive(Default)]
pub(crate) struct Batch {
    pub ops: Vec<Op>,
    pub regs: Vec<(u16, u32)>,
    pub bytes: Vec<u8>,
}

impl Batch {
    /// Writes `data` at `va`, after the last write if it ends there.
    pub fn write(&mut self, va: u64, data: &[u8]) {
        let at = self.bytes.len() as u32;
        self.bytes.extend_from_slice(data);
        if let Some(Op::Write { va: w, start, end }) = self.ops.last_mut()
            && *end == at
            && *w + (*end - *start) as u64 == va
        {
            *end += data.len() as u32;
            return;
        }
        self.ops.push(Op::Write { va, start: at, end: at + data.len() as u32 });
    }
}

/// Batches sent and not yet run, oldest first; emptied ones to reuse; how many were sent and run.
struct Stream {
    full: VecDeque<Batch>,
    free: Vec<Batch>,
    sent: u64,
    run: u64,
}

static STREAM: Mutex<Stream> = Mutex::new(Stream { full: VecDeque::new(), free: Vec::new(), sent: 0, run: 0 });
static STREAM_MOVED: Condvar = Condvar::new();

/// Batches the decoder may send ahead of the render thread before it waits.
const STREAM_DEPTH: usize = 16;

fn stream() -> std::sync::MutexGuard<'static, Stream> {
    STREAM.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sends `b` to the render thread and leaves an empty batch in its place.
pub(crate) fn send(b: &mut Batch) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        std::thread::Builder::new()
            .name("gpu render".into())
            .spawn(render_thread)
            .unwrap_or_else(|e| fatal(format!("the GPU render thread: {e}")));
    });
    let mut s = stream();
    #[cfg(feature = "renderer")]
    let tw = crate::perf::start();
    while s.full.len() >= STREAM_DEPTH {
        s = STREAM_MOVED.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    #[cfg(feature = "renderer")]
    crate::perf::since(&crate::perf::SEND_WAIT_NS, tw);
    let next = s.free.pop().unwrap_or_default();
    s.full.push_back(std::mem::replace(b, next));
    s.sent += 1;
    STREAM_MOVED.notify_all();
}

/// Waits until the render thread has run every batch sent.
pub(crate) fn wait_run() {
    let mut s = stream();
    #[cfg(feature = "renderer")]
    let t = crate::perf::start();
    while s.run < s.sent {
        s = STREAM_MOVED.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    #[cfg(feature = "renderer")]
    crate::perf::since(&crate::perf::RUN_WAIT_NS, t);
}

fn render_thread() {
    #[cfg(not(feature = "host"))]
    {
        unsafe extern "C" {
            fn perf_sample_here(name: *const std::ffi::c_char);
        }
        // SAFETY: a C string; the runtime only reads it.
        unsafe { perf_sample_here(c"render".as_ptr()) };
    }
    let mut replay = Replay::new();
    loop {
        let mut b = {
            let mut s = stream();
            while s.full.is_empty() {
                s = STREAM_MOVED.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            s.full.pop_front().unwrap()
        };
        {
            #[cfg(feature = "renderer")]
            let t = crate::perf::start();
            let _maps = MapsRead::new();
            for op in &b.ops {
                replay.run(op, &b);
            }
            #[cfg(feature = "renderer")]
            crate::perf::since(&crate::perf::REPLAY_NS, t);
        }
        b.ops.clear();
        b.regs.clear();
        b.bytes.clear();
        let mut s = stream();
        s.free.push(b);
        s.run += 1;
        STREAM_MOVED.notify_all();
    }
}

/// The render side's state: the engines' registers and constant buffer bindings as the stream
/// left them, and guest memory the GPU wrote since the last draw.
struct Replay {
    regs: Vec<[u32; NREGS]>,
    /// Constant buffers bound per stage (vertex, tessellation control and evaluation, geometry,
    /// pixel), by slot: address and size.
    cbufs: [[(u64, u32); 18]; 5],
    /// Guest memory the GPU wrote since the last draw: host address and size.
    dirty: Vec<(usize, usize)>,
    /// Per engine, the groups of 16 registers written since its last draw ([`Draw::changed`]).
    touched: [[u64; 4]; 8],
    dump: Option<std::path::PathBuf>,
    dumped: std::collections::HashSet<u64>,
    trace: u32,
}

impl Replay {
    fn new() -> Replay {
        Replay {
            regs: vec![[0; NREGS]; 8],
            cbufs: [[(0, 0); 18]; 5],
            dirty: vec![],
            touched: [[!0; 4]; 8],
            dump: std::env::var_os("THESEUS_DUMP_SHADERS").map(std::path::PathBuf::from),
            dumped: Default::default(),
            trace: std::env::var("THESEUS_TRACE_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        }
    }

    fn run(&mut self, op: &Op, b: &Batch) {
        match *op {
            Op::Regs { sub, start, end } => {
                let r = &mut self.regs[sub as usize];
                let t = &mut self.touched[sub as usize];
                for &(m, v) in &b.regs[start as usize..end as usize] {
                    r[m as usize] = v;
                    t[m as usize >> 10] |= 1 << (m as usize >> 4 & 63);
                }
            }
            Op::Cbuf { stage, slot, va, size } => self.cbufs[stage as usize][slot as usize] = (va, size),
            Op::Draw { sub, indexed, instances } => self.issue_draw(sub as usize, indexed, instances),
            Op::Compute { sub } => self.compute_launch(sub as usize),
            Op::Clear { sub, v } => self.clear(sub as usize, v),
            Op::Blit { sub } => self.blit(sub as usize),
            Op::Dma { sub, v } => self.dma_launch(sub as usize, v),
            Op::Write { va, start, end } => {
                let data = &b.bytes[start as usize..end as usize];
                let host = translate(va, data.len() as u64);
                before_write(host, data.len());
                // SAFETY: mapped guest memory, `data.len()` bytes.
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len()) };
                self.wrote(host, data.len());
            }
            Op::Release { va, value, long } => {
                if long {
                    release_long(va, value)
                } else {
                    release_u32(va, value as u32)
                }
            }
            Op::End { syncpt, inc } => {
                self.dirty.clear();
                if let Some(r) = renderer().as_mut() {
                    r.end_guest_submission();
                }
                if inc != 0 {
                    complete(render::Done::Syncpt(syncpt, inc));
                }
                submission_run();
            }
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

    /// A draw: programs from ProgramRegion (0x582) plus each stage's offset (Pipeline 0x800 +
    /// 0x10 stage: bit 0 enabled, then the offset); render targets by RtControl (0x487).
    fn issue_draw(&mut self, sub: usize, indexed: bool, instances: u32) {
        self.dump_draw(sub);
        let r = &self.regs[sub];
        for stage in [0, 2, 3, 4] {
            if r[0x800 + stage * 0x10] & 1 != 0 {
                fatal(format!("shader stage {stage} is not implemented"));
            }
        }
        let base = va_of(r[0x582], r[0x583]);
        let count = (r[0x487] & 0xf) as usize;
        let changed = std::mem::take(&mut self.touched[sub]);
        let r = &self.regs[sub];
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
            changed,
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
}
