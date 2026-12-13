//! The runtime's Rust half: the fallback for guest code that discovery missed at build time.
//!
//! When `rt_lookup` finds no lifted function for an address, it stores the address in the
//! context's `pc` and returns [`rt_interp_enter`]. That lifts the code at the address with the same
//! front end the builder uses, caches the GIR, runs it with the GIR interpreter, and appends the
//! address to the miss log so the next build can take it as a discovery root.

use gir::abi::Ctx;
use gir::{Function, Ord, RmwOp, Ty};
use interp::{Exit, Host};
use std::collections::{BTreeSet, HashMap};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{
    AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};
use std::sync::{Arc, Mutex, OnceLock};

type GuestFn = unsafe extern "C" fn(*mut Ctx);

#[repr(C)]
pub struct FnEntry {
    addr: u64,
    func: *const c_void,
}

unsafe extern "C" {
    fn rt_lookup(c: *mut Ctx, addr: u64) -> GuestFn;
    fn rt_svc(c: *mut Ctx, imm: u32, pc: u64);
    fn rt_sysread(c: *mut Ctx, reg: u32) -> u64;
    fn rt_syswrite(c: *mut Ctx, reg: u32, v: u64);
    fn rt_trap(c: *mut Ctx, pc: u64, why: *const c_char) -> !;
    fn rt_fatal(fmt: *const c_char, ...) -> !;
    fn rt_cas16(p: *mut c_void, expected: *mut u64, desired: *const u64);
}

// Every atomic access is SeqCst: at least as strong as any order GIR asks for.
const SC: Ordering = Ordering::SeqCst;

fn check_align(addr: u64, size: u32) {
    if !addr.is_multiple_of(size as u64) {
        fatal(&format!("misaligned {size}-byte atomic access at {addr:#x}"));
    }
}

/// Run `$body` with `$a` bound to the atomic of the access size at `$addr` (unsigned, or signed
/// for the signed min/max).
macro_rules! with_atomic {
    ($addr:expr, $size:expr, $signed:expr, |$a:ident, $t:ident| $body:expr) => {{
        let addr = $addr;
        check_align(addr, $size);
        unsafe {
            match ($size, $signed) {
                (1, false) => {
                    #[allow(dead_code)]
                    type $t = u8;
                    let $a = AtomicU8::from_ptr(addr as *mut u8);
                    $body
                }
                (2, false) => {
                    #[allow(dead_code)]
                    type $t = u16;
                    let $a = AtomicU16::from_ptr(addr as *mut u16);
                    $body
                }
                (4, false) => {
                    #[allow(dead_code)]
                    type $t = u32;
                    let $a = AtomicU32::from_ptr(addr as *mut u32);
                    $body
                }
                (8, false) => {
                    #[allow(dead_code)]
                    type $t = u64;
                    let $a = AtomicU64::from_ptr(addr as *mut u64);
                    $body
                }
                (1, true) => {
                    #[allow(dead_code)]
                    type $t = i8;
                    let $a = AtomicI8::from_ptr(addr as *mut i8);
                    $body
                }
                (2, true) => {
                    #[allow(dead_code)]
                    type $t = i16;
                    let $a = AtomicI16::from_ptr(addr as *mut i16);
                    $body
                }
                (4, true) => {
                    #[allow(dead_code)]
                    type $t = i32;
                    let $a = AtomicI32::from_ptr(addr as *mut i32);
                    $body
                }
                (8, true) => {
                    #[allow(dead_code)]
                    type $t = i64;
                    let $a = AtomicI64::from_ptr(addr as *mut i64);
                    $body
                }
                _ => fatal(&format!("{}-byte atomic access at {addr:#x}", $size)),
            }
        }
    }};
}

fn fatal(msg: &str) -> ! {
    let m = CString::new(msg.replace('\0', "?")).unwrap();
    unsafe { rt_fatal(c"%s".as_ptr(), m.as_ptr()) }
}

struct Config {
    image: &'static [u8],
    miss_log: String,
    lifted: Vec<u64>,
}

struct State {
    img: image::Image,
    starts: BTreeSet<u64>,
    cache: Mutex<HashMap<u64, Arc<Function>>>,
    log: Mutex<Option<File>>,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static STATE: OnceLock<State> = OnceLock::new();

/// Called once by the runtime before guest code runs. Cheap: the image is only parsed on the first
/// miss.
///
/// # Safety
/// `image` points to `image_size` bytes that live as long as the program; the string is
/// NUL-terminated; `table` points to `count` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_interp_init(
    image: *const u8,
    image_size: u64,
    miss_log: *const c_char,
    table: *const FnEntry,
    count: u64,
) {
    let s = |p: *const c_char| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    let lifted = (0..count as usize).map(|i| unsafe { (*table.add(i)).addr }).collect();
    let image = unsafe { std::slice::from_raw_parts(image, image_size as usize) };
    let cfg = Config { image, miss_log: s(miss_log), lifted };
    if CONFIG.set(cfg).is_err() {
        fatal("rt_interp_init called twice");
    }
}

fn state() -> &'static State {
    STATE.get_or_init(|| {
        let cfg = CONFIG.get().unwrap_or_else(|| fatal("interpreter used before rt_interp_init"));
        let img = image::Image::parse_elf(cfg.image).unwrap_or_else(|e| fatal(&format!("interpreter: image: {e}")));
        // The same kind of starts the builder uses, so branches to known functions stay tail calls.
        let mut starts: BTreeSet<u64> = img.function_symbols().map(|s| s.addr).collect();
        starts.insert(img.entry);
        starts.extend(cfg.lifted.iter().copied());
        let log = if cfg.miss_log.is_empty() {
            None
        } else {
            match File::options().create(true).append(true).open(&cfg.miss_log) {
                Ok(f) => Some(f),
                Err(e) => {
                    eprintln!("theseus: cannot open the miss log {}: {e}", cfg.miss_log);
                    None
                }
            }
        };
        State { img, starts, cache: Mutex::new(HashMap::new()), log: Mutex::new(log) }
    })
}

fn lifted(addr: u64) -> Arc<Function> {
    let st = state();
    if let Some(f) = st.cache.lock().unwrap().get(&addr) {
        return f.clone();
    }
    if !st.img.is_exec(addr) {
        fatal(&format!("no guest code at {addr:#x}: not in an executable segment"));
    }
    let f = Arc::new(a64::lift_function(&st.img, addr, &a64::function_name(&st.img, addr), &st.starts));
    let mut cache = st.cache.lock().unwrap();
    if let Some(f) = cache.get(&addr) {
        return f.clone();
    }
    cache.insert(addr, f.clone());
    if let Some(log) = st.log.lock().unwrap().as_mut() {
        let _ = writeln!(log, "{addr:#x}");
    }
    f
}

struct RtHost {
    c: *mut Ctx,
}

impl Host for RtHost {
    fn get(&mut self, l: gir::Loc) -> u128 {
        unsafe { (*self.c).get(l) }
    }
    fn set(&mut self, l: gir::Loc, v: u128) {
        unsafe { (*self.c).set(l, v) }
    }
    fn atomic_load(&mut self, addr: u64, size: u32, _: Ord) -> u128 {
        with_atomic!(addr, size, false, |a, T| a.load(SC) as u128)
    }
    fn atomic_store(&mut self, addr: u64, size: u32, v: u128, _: Ord) {
        with_atomic!(addr, size, false, |a, T| a.store(v as T, SC))
    }
    fn rmw(&mut self, op: RmwOp, addr: u64, size: u32, v: u128, _: Ord) -> u128 {
        let mask = Ty::from_bytes(size).mask();
        let signed = matches!(op, RmwOp::Smax | RmwOp::Smin);
        let old = with_atomic!(addr, size, signed, |a, T| {
            let v = v as T;
            (match op {
                RmwOp::Xchg => a.swap(v, SC),
                RmwOp::Add => a.fetch_add(v, SC),
                RmwOp::And => a.fetch_and(v, SC),
                RmwOp::Or => a.fetch_or(v, SC),
                RmwOp::Xor => a.fetch_xor(v, SC),
                RmwOp::Smax | RmwOp::Umax => a.fetch_max(v, SC),
                RmwOp::Smin | RmwOp::Umin => a.fetch_min(v, SC),
            }) as u128
        });
        old & mask
    }
    fn cmpxchg(&mut self, addr: u64, size: u32, expected: u128, new: u128, _: Ord) -> u128 {
        if size == 16 {
            check_align(addr, 16);
            let mut e = [expected as u64, (expected >> 64) as u64];
            let n = [new as u64, (new >> 64) as u64];
            unsafe { rt_cas16(addr as *mut c_void, e.as_mut_ptr(), n.as_ptr()) };
            return (e[1] as u128) << 64 | e[0] as u128;
        }
        with_atomic!(addr, size, false, |a, T| match a.compare_exchange(expected as T, new as T, SC, SC) {
            Ok(x) | Err(x) => x as u128,
        })
    }
    fn load(&mut self, addr: u64, size: u32) -> u128 {
        let mut b = [0u8; 16];
        // Guest addresses are host addresses.
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, b.as_mut_ptr(), size as usize) };
        u128::from_le_bytes(b)
    }
    fn store(&mut self, addr: u64, size: u32, v: u128) {
        let b = v.to_le_bytes();
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), addr as *mut u8, size as usize) };
    }
    fn fence(&mut self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
    fn call(&mut self, target: u64, ret: u64) -> bool {
        unsafe {
            rt_lookup(self.c, target)(self.c);
            (*self.c).pc == ret
        }
    }
    fn svc(&mut self, imm: u32, pc: u64) {
        unsafe { rt_svc(self.c, imm, pc) }
    }
    fn sys_read(&mut self, reg: u32) -> u64 {
        unsafe { rt_sysread(self.c, reg) }
    }
    fn sys_write(&mut self, reg: u32, v: u64) {
        unsafe { rt_syswrite(self.c, reg, v) }
    }
    fn helper(&mut self, id: u32, args: &[u128]) -> u128 {
        let mut a = [0u128; 3];
        a[..args.len()].copy_from_slice(args);
        helper(self.c, id, &a)
    }
    fn trap(&mut self, pc: u64, why: &str) -> ! {
        let w = CString::new(why.replace('\0', "?")).unwrap();
        unsafe { rt_trap(self.c, pc, w.as_ptr()) }
    }
}

/// The guest function `rt_lookup` returns for an address with no lifted code; the address is in
/// `c->pc`. Interpreted tail calls into more missed code loop here instead of growing the host
/// stack.
///
/// # Safety
/// `c` is the running guest context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_interp_enter(c: *mut Ctx) {
    let mut h = RtHost { c };
    let mut target = unsafe { (*c).pc };
    let outer = INTERP_FN.get();
    let r = loop {
        INTERP_FN.set(target);
        let f = lifted(target);
        match interp::run(&f, &mut h) {
            Exit::Return(a) => {
                unsafe { (*c).pc = a };
                break None;
            }
            Exit::Unwind => break None,
            Exit::Tail(a) => {
                let next = unsafe { rt_lookup(c, a) };
                if next as usize == rt_interp_enter as *const () as usize {
                    target = unsafe { (*c).pc };
                } else {
                    break Some(next);
                }
            }
        }
    };
    INTERP_FN.set(outer);
    if let Some(next) = r {
        unsafe { next(c) }
    }
}

thread_local! {
    /// The guest function this thread is interpreting, innermost first (0: none), for the fault
    /// report.
    static INTERP_FN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The guest function the calling thread is interpreting, or 0 (the runtime's fault report).
#[unsafe(no_mangle)]
pub extern "C" fn rt_interp_current() -> u64 {
    INTERP_FN.get()
}

fn helper(c: *mut Ctx, id: u32, args: &[u128; 3]) -> u128 {
    match a64::helpers::call(id, args) {
        Some(r) => r,
        None => {
            let w = CString::new(format!("unknown front-end helper {id:#x}")).unwrap();
            unsafe { rt_trap(c, (*c).pc, w.as_ptr()) }
        }
    }
}

/// `gir::Op::Helper` for lifted code: `p[1..4]` are the operands, the result goes to `p[0]`.
///
/// # Safety
/// `c` is the running guest context, `p` points to four 16-byte aligned 128-bit values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_helper(c: *mut Ctx, id: u32, p: *mut [u128; 4]) {
    let p = unsafe { &mut *p };
    p[0] = helper(c, id, &[p[1], p[2], p[3]]);
}

// Arm's FRECPE / FRSQRTE for lifted code (the LLVM back end calls these a lane at a time).

#[unsafe(no_mangle)]
pub extern "C" fn rt_frecpe32(x: u32) -> u32 {
    interp::fp::recpe(x as u64, 32) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_frecpe64(x: u64) -> u64 {
    interp::fp::recpe(x, 64)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_frsqrte32(x: u32) -> u32 {
    interp::fp::rsqrte(x as u64, 32) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_frsqrte64(x: u64) -> u64 {
    interp::fp::rsqrte(x, 64)
}
