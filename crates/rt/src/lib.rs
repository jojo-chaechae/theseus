//! The runtime's Rust half: the fallback for guest code that discovery missed at build time.
//!
//! When `rt_lookup` finds no lifted function for an address, it stores the address in the
//! context's `pc` and returns [`rt_interp_enter`]. That lifts the code at the address with the same
//! front end the builder uses, caches the GIR, runs it with the GIR interpreter, and appends the
//! address to the miss log so the next build can take it as a discovery root.

use gir::Function;
use gir::abi::Ctx;
use interp::{Exit, Host};
use std::collections::{BTreeSet, HashMap};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::io::Write;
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
}

fn fatal(msg: &str) -> ! {
    let m = CString::new(msg.replace('\0', "?")).unwrap();
    unsafe { rt_fatal(c"%s".as_ptr(), m.as_ptr()) }
}

struct Config {
    image_path: String,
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
/// The strings are NUL-terminated; `table` points to `count` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_interp_init(
    image_path: *const c_char,
    miss_log: *const c_char,
    table: *const FnEntry,
    count: u64,
) {
    let s = |p: *const c_char| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    let lifted = (0..count as usize).map(|i| unsafe { (*table.add(i)).addr }).collect();
    let cfg = Config { image_path: s(image_path), miss_log: s(miss_log), lifted };
    if CONFIG.set(cfg).is_err() {
        fatal("rt_interp_init called twice");
    }
}

fn state() -> &'static State {
    STATE.get_or_init(|| {
        let cfg = CONFIG.get().unwrap_or_else(|| fatal("interpreter used before rt_interp_init"));
        let img = image::Image::load(std::path::Path::new(&cfg.image_path))
            .unwrap_or_else(|e| fatal(&format!("interpreter: image {}: {e}", cfg.image_path)));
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
    fn get(&mut self, l: gir::Loc) -> u64 {
        unsafe { (*self.c).get(l) }
    }
    fn set(&mut self, l: gir::Loc, v: u64) {
        unsafe { (*self.c).set(l, v) }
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
    fn call(&mut self, target: u64) {
        unsafe { rt_lookup(self.c, target)(self.c) }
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
    loop {
        let f = lifted(target);
        match interp::run(&f, &mut h) {
            Exit::Return => return,
            Exit::Tail(a) => {
                let next = unsafe { rt_lookup(c, a) };
                if next as usize == rt_interp_enter as usize {
                    target = unsafe { (*c).pc };
                } else {
                    return unsafe { next(c) };
                }
            }
        }
    }
}
