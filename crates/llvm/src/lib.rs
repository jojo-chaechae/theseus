//! GIR to textual LLVM IR.
//!
//! Every guest function becomes `void @f_<addr>(ptr %ctx)`. Guest locations a function touches
//! live in allocas (LLVM promotes them to SSA registers) and are synced with the context at
//! entry, around calls and supervisor calls, and at every exit, except what the source ABI's
//! [`SyncPolicy`] lets calls and returns skip. Guest addresses are host addresses, so memory
//! accesses are plain loads and stores through `inttoptr`.
//!
//! The context layout must match `runtime/include/theseus/rt.h`.

use gir::abi::{
    OFF_FPCR, OFF_FPSR, OFF_PC, OFF_TPIDR, OFF_TPIDRRO, SYS_FPCR, SYS_FPSR, SYS_TPIDR_EL0, SYS_TPIDRRO_EL0, loc_off,
};
use gir::{
    BinOp, Cast, Elem, FBinOp, FPred, FUnOp, Function, Loc, Op, Ord, Pred, RmwOp, RoundMode, SyncPolicy, Term, Ty,
    UnOp, Val,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// The runtime ABI this emitter targets.
pub use gir::abi::ABI_VERSION;

pub struct ModuleMeta {
    pub entry: u64,
    pub image_path: String,
    /// Where the runtime appends the addresses it had to interpret (empty: no log).
    pub miss_log: String,
    /// What the source ABI lets calls and returns leave unsynced.
    pub sync: SyncPolicy,
    /// The source platform pack's settings, opaque here (`theseus_platform_config`).
    pub platform_config: Vec<u8>,
    /// Native functions (`void name(ThCtx *)`) called on entry to the guest function at the
    /// address, before its body reads any register: a game pack's hooks.
    pub hooks: BTreeMap<u64, String>,
}

fn loc_name(l: Loc) -> String {
    l.to_string()
}

fn ord(o: Ord) -> &'static str {
    match o {
        Ord::Relaxed => "monotonic",
        Ord::Acquire => "acquire",
        Ord::Release => "release",
        Ord::AcqRel => "acq_rel",
        Ord::SeqCst => "seq_cst",
    }
}

/// The strongest ordering LLVM allows for the failure side of a cmpxchg with this success order.
fn fail_ord(o: Ord) -> &'static str {
    match o {
        Ord::Relaxed | Ord::Release => "monotonic",
        Ord::Acquire | Ord::AcqRel => "acquire",
        Ord::SeqCst => "seq_cst",
    }
}

fn successors(t: &Term) -> Vec<usize> {
    match t {
        Term::Br(b) => vec![b.0 as usize],
        Term::CondBr(_, a, b) => vec![a.0 as usize, b.0 as usize],
        Term::Switch(_, cases) => cases.iter().map(|(_, b)| b.0 as usize).collect(),
        _ => Vec::new(),
    }
}

/// Whether an instruction can change memory or hand control to code that can (calls, atomics,
/// fences, supervisor calls), which keeps LLVM from reusing loads across it.
fn writes_memory(op: &Op) -> bool {
    matches!(
        op,
        Op::Store(..)
            | Op::AtomicStore(..)
            | Op::Rmw(..)
            | Op::Cmpxchg(..)
            | Op::Fence
            | Op::Call(..)
            | Op::CallIndirect(..)
            | Op::Svc { .. }
            | Op::SysWrite(..)
    )
}

/// The blocks that belong to a loop with no store, call or atomic in it, found from the backward
/// edges (to a block at a lower or equal guest address): a spin on a lock word, a flag another
/// thread sets. Plain loads there must not be hoisted out of the loop. Loops that do write or call
/// are left alone; LLVM has to reload across those.
fn poll_blocks(f: &Function) -> Vec<bool> {
    let n = f.blocks.len();
    let mut poll = vec![false; n];
    let succ: Vec<Vec<usize>> = f.blocks.iter().map(|b| successors(&b.term)).collect();
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate() {
        for &s in ss {
            pred[s].push(b);
        }
    }
    let has_load = |b: usize| f.blocks[b].insts.iter().any(|i| matches!(i.op, Op::Load(..)));
    let pure = |b: usize| !f.blocks[b].insts.iter().any(|i| writes_memory(&i.op));
    for b in 0..n {
        for &h in &succ[b] {
            if f.blocks[h].addr > f.blocks[b].addr {
                continue;
            }
            // The loop: what reaches b without passing h, that h reaches without passing b's
            // own loop back to h again.
            let mut body = vec![false; n];
            body[h] = true;
            let mut stack = Vec::new();
            if !body[b] {
                body[b] = true;
                stack.push(b);
            }
            while let Some(x) = stack.pop() {
                for &p in &pred[x] {
                    if !body[p] {
                        body[p] = true;
                        stack.push(p);
                    }
                }
            }
            let mut fwd = vec![false; n];
            fwd[h] = true;
            let mut stack = vec![h];
            while let Some(x) = stack.pop() {
                for &s in &succ[x] {
                    if body[s] && !fwd[s] {
                        fwd[s] = true;
                        stack.push(s);
                    }
                }
            }
            let members: Vec<usize> = (0..n).filter(|&i| body[i] && fwd[i]).collect();
            if members.len() <= 16 && members.iter().all(|&i| pure(i)) {
                for &i in &members {
                    if has_load(i) {
                        poll[i] = true;
                    }
                }
            }
        }
    }
    poll
}

/// Context fields: flags are bytes, everything else 8-byte aligned (the i128 monitor value too).
fn ctx_align(ty: Ty) -> u32 {
    if ty == Ty::I1 { 1 } else { 8 }
}

/// An integer constant (other types are materialized by a bitcast where they are defined).
fn lit(ty: Ty, v: u128) -> String {
    match ty {
        Ty::I1 => (if v & 1 == 1 { "true" } else { "false" }).to_string(),
        Ty::I128 => format!("{}", v as i128),
        _ => {
            let b = ty.bits();
            format!("{}", ((v << (128 - b)) as i128) >> (128 - b))
        }
    }
}

/// All ones in every lane.
fn all_ones(ty: Ty) -> String {
    match ty {
        Ty::I1 => "true".into(),
        Ty::Vec(Elem::I1, _) => "splat (i1 true)".into(),
        Ty::Vec(e, _) => format!("splat ({} -1)", e.ty()),
        _ => "-1".into(),
    }
}

fn cstr(s: &str) -> (usize, String) {
    let mut out = String::new();
    for &b in s.as_bytes() {
        if b.is_ascii_graphic() && b != b'"' && b != b'\\' || b == b' ' {
            out.push(b as char);
        } else {
            write!(out, "\\{b:02X}").unwrap();
        }
    }
    out.push_str("\\00");
    (s.len() + 1, out)
}

pub fn fn_symbol(addr: u64) -> String {
    format!("f_{addr:x}")
}

struct Module {
    out: String,
    decls: BTreeSet<String>,
    strings: Vec<String>,
    /// Every function of the program, and those this module defines.
    defined: BTreeSet<u64>,
    local: BTreeSet<u64>,
    /// Functions of other modules this one calls.
    referenced: BTreeSet<u64>,
}

/// The whole program as one LLVM module.
pub fn emit_module(funcs: &[Function], meta: &ModuleMeta) -> String {
    let all: BTreeSet<u64> = funcs.iter().map(|f| f.addr).collect();
    let refs: Vec<&Function> = funcs.iter().collect();
    let mut text = emit_functions(&refs, &all, meta);
    text.push_str(&emit_program(&all, meta, false));
    text
}

/// Which of `n` shards a function goes to: 16 KiB blocks of the guest address space dealt out in
/// turn, so a function stays in its shard from one build to the next.
pub fn shard_of(addr: u64, n: usize) -> usize {
    ((addr >> 14) % n as u64) as usize
}

/// The program as `n` modules of functions (see [`shard_of`]) and, last (number `n`), one module
/// with the function table and the program's settings, handed to `sink` one at a time. They are
/// compiled separately and linked.
pub fn emit_shards(funcs: &[Function], meta: &ModuleMeta, n: usize, sink: &mut dyn FnMut(usize, String)) {
    let all: BTreeSet<u64> = funcs.iter().map(|f| f.addr).collect();
    let mut groups: Vec<Vec<&Function>> = vec![Vec::new(); n];
    for f in funcs {
        groups[shard_of(f.addr, n)].push(f);
    }
    for (i, g) in groups.iter().enumerate() {
        sink(i, emit_functions(g, &all, meta));
    }
    sink(n, emit_program(&all, meta, true));
}

/// A module defining `funcs`; calls to the program's other functions (`all`) are to declarations.
fn emit_functions(funcs: &[&Function], all: &BTreeSet<u64>, meta: &ModuleMeta) -> String {
    let mut m = Module {
        out: String::new(),
        decls: BTreeSet::new(),
        strings: Vec::new(),
        defined: all.clone(),
        local: funcs.iter().map(|f| f.addr).collect(),
        referenced: BTreeSet::new(),
    };
    m.out.push_str("; generated by theseus: lifted guest code\n\n");
    for f in funcs {
        let hook = meta.hooks.get(&f.addr).map(String::as_str);
        if let Some(h) = hook {
            m.decls.insert(format!("declare void @{h}(ptr)"));
        }
        FnEmit::new(&mut m, f, &meta.sync, hook).emit();
    }

    let o = &mut m.out;
    o.push_str("\ndeclare ptr @rt_lookup(ptr, i64)\n");
    o.push_str("declare void @rt_svc(ptr, i32, i64)\n");
    o.push_str("declare i64 @rt_sysread(ptr, i32)\n");
    o.push_str("declare void @rt_syswrite(ptr, i32, i64)\n");
    o.push_str("declare void @rt_helper(ptr, i32, ptr)\n");
    o.push_str("declare void @rt_trap(ptr, i64, ptr) noreturn\n");
    for d in &m.decls {
        writeln!(o, "{d}").unwrap();
    }
    for a in &m.referenced {
        writeln!(o, "declare hidden void @{}(ptr) nounwind", fn_symbol(*a)).unwrap();
    }
    o.push('\n');
    for (i, s) in m.strings.iter().enumerate() {
        let (n, text) = cstr(s);
        writeln!(o, "@.str.{i} = private unnamed_addr constant [{n} x i8] c\"{text}\"").unwrap();
    }
    // Calls almost always return where they were made from.
    o.push_str("\n!0 = !{!\"branch_weights\", i32 2000, i32 1}\n");
    m.out
}

/// The function table and the program's settings; `declare`: the functions are in other modules.
fn emit_program(all: &BTreeSet<u64>, meta: &ModuleMeta, declare: bool) -> String {
    let mut out = String::new();
    let o = &mut out;
    if declare {
        o.push_str("; generated by theseus: the lifted program's table and settings\n\n");
        for a in all {
            writeln!(o, "declare hidden void @{}(ptr) nounwind", fn_symbol(*a)).unwrap();
        }
    }
    let addrs: Vec<u64> = all.iter().copied().collect();
    writeln!(o, "\n@theseus_fn_count = hidden constant i64 {}", addrs.len()).unwrap();
    if addrs.is_empty() {
        o.push_str("@theseus_fn_table = hidden constant [0 x { i64, ptr }] zeroinitializer\n");
    } else {
        write!(o, "@theseus_fn_table = hidden constant [{} x {{ i64, ptr }}] [", addrs.len()).unwrap();
        for (i, a) in addrs.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            write!(o, "\n  {{ i64, ptr }} {{ i64 {}, ptr @{} }}", *a as i64, fn_symbol(*a)).unwrap();
        }
        o.push_str("\n]\n");
    }
    writeln!(o, "@theseus_entry = hidden constant i64 {}", meta.entry as i64).unwrap();
    writeln!(o, "@theseus_abi_version = hidden constant i32 {ABI_VERSION}").unwrap();
    let (n, text) = cstr(&meta.image_path);
    writeln!(o, "@theseus_image_path = hidden constant [{n} x i8] c\"{text}\"").unwrap();
    let (n, text) = cstr(&meta.miss_log);
    writeln!(o, "@theseus_miss_log = hidden constant [{n} x i8] c\"{text}\"").unwrap();
    let cfg = &meta.platform_config;
    let bytes: String = cfg.iter().map(|b| format!("\\{b:02X}")).collect();
    writeln!(o, "@theseus_platform_config = hidden constant [{} x i8] c\"{bytes}\"", cfg.len()).unwrap();
    writeln!(o, "@theseus_platform_config_size = hidden constant i64 {}", cfg.len()).unwrap();
    out
}

struct FnEmit<'a> {
    m: &'a mut Module,
    f: &'a Function,
    locs: Vec<Loc>,
    sync: &'a SyncPolicy,
    /// The native function called on entry (see [`ModuleMeta::hooks`]).
    hook: Option<&'a str>,
    tmp: u32,
    /// The block being emitted is part of a loop that only reads memory (see [`poll_blocks`]).
    poll: bool,
}

/// Which locations a sync point writes or reads.
#[derive(Clone, Copy)]
enum Sync {
    All,
    BeforeCall,
    AfterCall,
    Return,
}

impl<'a> FnEmit<'a> {
    fn new(m: &'a mut Module, f: &'a Function, sync: &'a SyncPolicy, hook: Option<&'a str>) -> Self {
        FnEmit { m, f, locs: f.locs_used().into_iter().collect(), sync, hook, tmp: 0, poll: false }
    }

    fn synced(&self, at: Sync) -> Vec<Loc> {
        let skip = match at {
            Sync::All => return self.locs.clone(),
            Sync::BeforeCall => &self.sync.call_unread,
            Sync::AfterCall => &self.sync.call_kept,
            Sync::Return => &self.sync.ret_dead,
        };
        self.locs.iter().copied().filter(|l| !skip.contains(l)).collect()
    }

    fn line(&mut self, s: impl AsRef<str>) {
        self.m.out.push_str("  ");
        self.m.out.push_str(s.as_ref());
        self.m.out.push('\n');
    }

    fn t(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }

    fn v(&self, v: Val) -> String {
        match self.f.konst(v) {
            Some(k) if self.f.ty(v).is_int() => lit(self.f.ty(v), k),
            _ => format!("%v{}", v.0),
        }
    }

    /// `ty v` for an operand.
    fn tv(&self, v: Val) -> String {
        format!("{} {}", self.ty(v), self.v(v))
    }

    fn ty(&self, v: Val) -> Ty {
        self.f.ty(v)
    }

    fn intrinsic(&mut self, name: &str, ty: Ty, params: &str) -> String {
        let full = format!("llvm.{name}.{}", ty.mangle());
        self.m.decls.insert(format!("declare {ty} @{full}({params})"));
        full
    }

    /// `d = call @llvm.<name>.<ty>(args)` for a lane-wise intrinsic whose operands all have type `ty`.
    fn call_same(&mut self, d: &str, name: &str, ty: Ty, args: &[Val]) {
        let params = vec![ty.to_string(); args.len()].join(", ");
        let f = self.intrinsic(name, ty, &params);
        let a: Vec<String> = args.iter().map(|&a| self.tv(a)).collect();
        self.line(format!("{d} = call {ty} @{f}({})", a.join(", ")));
    }

    /// llvm.minimum / llvm.maximum with a quiet result: GIR's FP operations return quiet NaNs, and
    /// LLVM may pass a signaling NaN operand through (x86 lowers these to selects). FMINNM after
    /// FMIN, as in the pairwise reductions, depends on it.
    fn min_max(&mut self, d: &str, op: &str, ty: Ty, a: &str, b: &str) {
        let t = self.t();
        let f = self.intrinsic(op, ty, &format!("{ty}, {ty}"));
        self.line(format!("{t} = call {ty} @{f}({ty} {a}, {ty} {b})"));
        let c = self.intrinsic("canonicalize", ty, &ty.to_string());
        self.line(format!("{d} = call {ty} @{c}({ty} {t})"));
    }

    /// Arm's FMINNM / FMAXNM: a quiet NaN is replaced by the identity (+inf for min, -inf for max)
    /// when the other operand is not a quiet NaN, then minimum / maximum (NaN if either is NaN,
    /// -0 < +0). LLVM's minnum would leave the sign of a zero result open.
    fn min_max_num(&mut self, d: &str, ty: Ty, a: Val, b: Val, op: &str, identity: &str) {
        let s = ty.scalar();
        let ie = match s.bits() {
            16 => Elem::I16,
            32 => Elem::I32,
            _ => Elem::I64,
        };
        let it = ty.with_elem(ie);
        // The top fraction bit: set in a quiet NaN.
        let qbit = 1u128
            << match s.bits() {
                16 => 9,
                32 => 22,
                _ => 51,
            };
        let splat = |x: String, t: Ty| if t.lanes() > 1 { format!("splat ({} {x})", t.scalar()) } else { x };
        let cty = ty.with_elem(Elem::I1);
        let quiet = |e: &mut Self, v: Val| -> String {
            let (nan, ib, q, qn, r) = (e.t(), e.t(), e.t(), e.t(), e.t());
            let sv = e.v(v);
            e.line(format!("{nan} = fcmp uno {ty} {sv}, {sv}"));
            e.line(format!("{ib} = bitcast {ty} {sv} to {it}"));
            e.line(format!("{q} = and {it} {ib}, {}", splat(lit(it.scalar(), qbit), it)));
            e.line(format!("{qn} = icmp ne {it} {q}, zeroinitializer"));
            e.line(format!("{r} = and {cty} {nan}, {qn}"));
            r
        };
        let (qa, qb) = (quiet(self, a), quiet(self, b));
        let (nqa, nqb, ra, rb, a2, b2) = (self.t(), self.t(), self.t(), self.t(), self.t(), self.t());
        let ones = all_ones(cty);
        self.line(format!("{nqa} = xor {cty} {qa}, {ones}"));
        self.line(format!("{nqb} = xor {cty} {qb}, {ones}"));
        self.line(format!("{ra} = and {cty} {qa}, {nqb}"));
        self.line(format!("{rb} = and {cty} {qb}, {nqa}"));
        let idv = splat(identity.to_string(), ty);
        let (sa, sb) = (self.v(a), self.v(b));
        self.line(format!("{a2} = select {cty} {ra}, {ty} {idv}, {ty} {sa}"));
        self.line(format!("{b2} = select {cty} {rb}, {ty} {idv}, {ty} {sb}"));
        self.min_max(d, op, ty, &a2, &b2);
    }

    /// Arm's estimate instructions, through the runtime, a lane at a time.
    fn estimate(&mut self, d: &str, rt_fn: &str, a: Val) {
        let ty = self.ty(a);
        let (s, it) = (ty.scalar(), Ty::from_bits(ty.scalar().bits()));
        let name = format!("{rt_fn}{}", s.bits());
        self.m.decls.insert(format!("declare {it} @{name}({it})"));
        let one = |e: &mut Self, x: &str| -> String {
            let (i, r, f) = (e.t(), e.t(), e.t());
            e.line(format!("{i} = bitcast {s} {x} to {it}"));
            e.line(format!("{r} = call {it} @{name}({it} {i})"));
            e.line(format!("{f} = bitcast {it} {r} to {s}"));
            f
        };
        if ty.lanes() == 1 {
            let r = one(self, &self.v(a));
            self.line(format!("{d} = bitcast {s} {r} to {s}"));
            return;
        }
        let mut acc = "poison".to_string();
        for l in 0..ty.lanes() {
            let x = self.t();
            let s_ = format!("{x} = extractelement {} {}, i64 {l}", ty, self.v(a));
            self.line(s_);
            let r = one(self, &x);
            let n = if l + 1 == ty.lanes() { d.to_string() } else { self.t() };
            self.line(format!("{n} = insertelement {ty} {acc}, {s} {r}, i64 {l}"));
            acc = n;
        }
    }

    /// A value of at most 128 bits as i128, zero-extended.
    fn widen_i128(&mut self, v: Val, ty: Ty) -> String {
        let sv = self.v(v);
        if ty == Ty::I128 {
            return sv;
        }
        let it = Ty::from_bits(ty.bits());
        let x = if ty == it {
            sv
        } else {
            let t = self.t();
            self.line(format!("{t} = bitcast {ty} {sv} to {it}"));
            t
        };
        if it == Ty::I128 {
            return x;
        }
        let t = self.t();
        self.line(format!("{t} = zext {it} {x} to i128"));
        t
    }

    /// `d` = the low bits of the i128 `r` as `ty`.
    fn narrow_i128(&mut self, d: &str, r: &str, ty: Ty) {
        let it = Ty::from_bits(ty.bits());
        let x = if it == Ty::I128 {
            r.to_string()
        } else if it == ty {
            self.line(format!("{d} = trunc i128 {r} to {it}"));
            return;
        } else {
            let t = self.t();
            self.line(format!("{t} = trunc i128 {r} to {it}"));
            t
        };
        if it == ty {
            self.line(format!("{d} = add i128 {x}, 0"));
        } else {
            self.line(format!("{d} = bitcast {it} {x} to {ty}"));
        }
    }

    fn spill(&mut self, at: Sync) {
        for l in self.synced(at) {
            let n = loc_name(l);
            let t = self.t();
            let ty = l.ty();
            if ty == Ty::I1 {
                self.line(format!("{t} = load i1, ptr %l.{n}"));
                let t2 = self.t();
                self.line(format!("{t2} = zext i1 {t} to i8"));
                self.line(format!("store i8 {t2}, ptr %p.{n}"));
            } else {
                self.line(format!("{t} = load {ty}, ptr %l.{n}"));
                self.line(format!("store {ty} {t}, ptr %p.{n}, align {}", ctx_align(ty)));
            }
        }
    }

    fn reload(&mut self, at: Sync) {
        for l in self.synced(at) {
            let n = loc_name(l);
            let t = self.t();
            let ty = l.ty();
            if ty == Ty::I1 {
                self.line(format!("{t} = load i8, ptr %p.{n}"));
                let t2 = self.t();
                self.line(format!("{t2} = icmp ne i8 {t}, 0"));
                self.line(format!("store i1 {t2}, ptr %l.{n}"));
            } else {
                self.line(format!("{t} = load {ty}, ptr %p.{n}, align {}", ctx_align(ty)));
                self.line(format!("store {ty} {t}, ptr %l.{n}"));
            }
        }
    }

    fn ptr(&mut self, a: Val) -> String {
        let p = self.t();
        let s = format!("{p} = inttoptr i64 {} to ptr", self.v(a));
        self.line(s);
        p
    }

    fn call_target(&mut self, addr: u64, tail: bool) {
        let kw = if tail { "musttail call" } else { "call" };
        if self.m.defined.contains(&addr) {
            if !self.m.local.contains(&addr) {
                self.m.referenced.insert(addr);
            }
            self.line(format!("{kw} void @{}(ptr %c)", fn_symbol(addr)));
        } else {
            let fp = self.t();
            self.line(format!("{fp} = call ptr @rt_lookup(ptr %c, i64 {})", addr as i64));
            self.line(format!("{kw} void {fp}(ptr %c)"));
        }
    }

    fn emit(&mut self) {
        let f = self.f;
        writeln!(self.m.out, "; {} @{:#x}", f.name, f.addr).unwrap();
        writeln!(self.m.out, "define hidden void @{}(ptr %c) nounwind {{\nentry:", fn_symbol(f.addr)).unwrap();
        for l in self.locs.clone() {
            let n = loc_name(l);
            self.line(format!("%l.{n} = alloca {}", l.ty()));
            self.line(format!("%p.{n} = getelementptr inbounds i8, ptr %c, i64 {}", loc_off(l)));
        }
        if f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i.op, Op::Helper(..)))) {
            self.line("%helper = alloca [4 x i128], align 16");
        }
        if let Some(h) = self.hook {
            self.line(format!("call void @{h}(ptr %c)"));
        }
        self.reload(Sync::All);
        self.line("br label %b0");
        let poll = poll_blocks(f);
        for (i, b) in f.blocks.iter().enumerate() {
            writeln!(self.m.out, "b{i}:  ; {:#x}", b.addr).unwrap();
            self.poll = poll[i];
            for inst in &b.insts {
                self.inst(inst.dst, &inst.op);
            }
            self.term(&b.term);
        }
        self.m.out.push_str("}\n\n");
    }

    fn inst(&mut self, dst: Option<Val>, op: &Op) {
        let d = dst.map(|v| format!("%v{}", v.0)).unwrap_or_default();
        match op {
            Op::Const(k) => {
                let ty = self.f.ty(dst.unwrap());
                if !ty.is_int() {
                    let it = Ty::from_bits(ty.bits());
                    self.line(format!("{d} = bitcast {it} {} to {ty}", lit(it, *k)));
                }
            }
            Op::Get(l) => self.line(format!("{d} = load {}, ptr %l.{}", l.ty(), loc_name(*l))),
            Op::Set(l, v) => {
                let s = format!("store {} {}, ptr %l.{}", l.ty(), self.v(*v), loc_name(*l));
                self.line(s)
            }
            Op::Bin(op, a, b) => {
                let ty = self.ty(*a);
                let (a, b) = (self.v(*a), self.v(*b));
                match op {
                    BinOp::UDiv => {
                        let z = self.t();
                        let dv = self.t();
                        let q = self.t();
                        self.line(format!("{z} = icmp eq {ty} {b}, 0"));
                        self.line(format!("{dv} = select i1 {z}, {ty} 1, {ty} {b}"));
                        self.line(format!("{q} = udiv {ty} {a}, {dv}"));
                        self.line(format!("{d} = select i1 {z}, {ty} 0, {ty} {q}"));
                    }
                    BinOp::SDiv => {
                        let min = lit(ty, 1u128 << (ty.bits() - 1));
                        let (z, ma, mb, ov, bad, dv, q) =
                            (self.t(), self.t(), self.t(), self.t(), self.t(), self.t(), self.t());
                        self.line(format!("{z} = icmp eq {ty} {b}, 0"));
                        self.line(format!("{ma} = icmp eq {ty} {a}, {min}"));
                        self.line(format!("{mb} = icmp eq {ty} {b}, -1"));
                        self.line(format!("{ov} = and i1 {ma}, {mb}"));
                        self.line(format!("{bad} = or i1 {z}, {ov}"));
                        self.line(format!("{dv} = select i1 {bad}, {ty} 1, {ty} {b}"));
                        self.line(format!("{q} = sdiv {ty} {a}, {dv}"));
                        self.line(format!("{d} = select i1 {z}, {ty} 0, {ty} {q}"));
                    }
                    _ => {
                        let name = match op {
                            BinOp::Add => "add",
                            BinOp::Sub => "sub",
                            BinOp::Mul => "mul",
                            BinOp::And => "and",
                            BinOp::Or => "or",
                            BinOp::Xor => "xor",
                            BinOp::Shl => "shl",
                            BinOp::Lshr => "lshr",
                            BinOp::Ashr => "ashr",
                            BinOp::Smin => "smin",
                            BinOp::Smax => "smax",
                            BinOp::Umin => "umin",
                            BinOp::Umax => "umax",
                            BinOp::SaddSat => "sadd.sat",
                            BinOp::UaddSat => "uadd.sat",
                            BinOp::SsubSat => "ssub.sat",
                            BinOp::UsubSat => "usub.sat",
                            BinOp::UDiv | BinOp::SDiv => unreachable!(),
                        };
                        let intrinsic = matches!(
                            op,
                            BinOp::Smin
                                | BinOp::Smax
                                | BinOp::Umin
                                | BinOp::Umax
                                | BinOp::SaddSat
                                | BinOp::UaddSat
                                | BinOp::SsubSat
                                | BinOp::UsubSat
                        );
                        if intrinsic {
                            let f = self.intrinsic(name, ty, &format!("{ty}, {ty}"));
                            self.line(format!("{d} = call {ty} @{f}({ty} {a}, {ty} {b})"));
                        } else {
                            self.line(format!("{d} = {name} {ty} {a}, {b}"));
                        }
                    }
                }
            }
            Op::Un(op, a) => {
                let ty = self.ty(*a);
                let a = self.v(*a);
                match op {
                    UnOp::Not => self.line(format!("{d} = xor {ty} {a}, {}", all_ones(ty))),
                    UnOp::Clz => {
                        let f = self.intrinsic("ctlz", ty, &format!("{ty}, i1"));
                        self.line(format!("{d} = call {ty} @{f}({ty} {a}, i1 false)"));
                    }
                    UnOp::Rbit | UnOp::Bswap | UnOp::Popcnt => {
                        let name = match op {
                            UnOp::Rbit => "bitreverse",
                            UnOp::Bswap => "bswap",
                            _ => "ctpop",
                        };
                        let f = self.intrinsic(name, ty, &format!("{ty}"));
                        self.line(format!("{d} = call {ty} @{f}({ty} {a})"));
                    }
                }
            }
            Op::Cmp(p, a, b) => {
                let ty = self.ty(*a);
                let pred = match p {
                    Pred::Eq => "eq",
                    Pred::Ne => "ne",
                    Pred::Ult => "ult",
                    Pred::Ule => "ule",
                    Pred::Ugt => "ugt",
                    Pred::Uge => "uge",
                    Pred::Slt => "slt",
                    Pred::Sle => "sle",
                    Pred::Sgt => "sgt",
                    Pred::Sge => "sge",
                };
                let s = format!("{d} = icmp {pred} {ty} {}, {}", self.v(*a), self.v(*b));
                self.line(s);
            }
            Op::Select(c, a, b) => {
                let s = format!("{d} = select {}, {}, {}", self.tv(*c), self.tv(*a), self.tv(*b));
                self.line(s);
            }
            Op::Cast(k, v) => {
                let from = self.ty(*v);
                let to = self.f.ty(dst.unwrap());
                let name = match k {
                    Cast::Zext => "zext",
                    Cast::Sext => "sext",
                    Cast::Trunc => "trunc",
                    Cast::Bitcast => "bitcast",
                    Cast::FpExt => "fpext",
                    Cast::FpTrunc => "fptrunc",
                    Cast::SiToFp => "sitofp",
                    Cast::UiToFp => "uitofp",
                    Cast::FpToSiSat | Cast::FpToUiSat => {
                        let n = if *k == Cast::FpToSiSat { "fptosi" } else { "fptoui" };
                        let full = format!("llvm.{n}.sat.{}.{}", to.mangle(), from.mangle());
                        self.m.decls.insert(format!("declare {to} @{full}({from})"));
                        let s = format!("{d} = call {to} @{full}({})", self.tv(*v));
                        self.line(s);
                        return;
                    }
                };
                let s = format!("{d} = {name} {from} {} to {to}", self.v(*v));
                self.line(s);
            }
            Op::Fshr(a, b, c) => {
                let ty = self.ty(*a);
                let f = self.intrinsic("fshr", ty, &format!("{ty}, {ty}, {ty}"));
                let s = format!("{d} = call {ty} @{f}({ty} {}, {ty} {}, {ty} {})", self.v(*a), self.v(*b), self.v(*c));
                self.line(s);
            }
            Op::FBin(op, a, b) => {
                let ty = self.ty(*a);
                let name = match op {
                    FBinOp::Add => "fadd",
                    FBinOp::Sub => "fsub",
                    FBinOp::Mul => "fmul",
                    FBinOp::Div => "fdiv",
                    FBinOp::Min | FBinOp::Max => {
                        let (sa, sb) = (self.v(*a), self.v(*b));
                        let op = if *op == FBinOp::Min { "minimum" } else { "maximum" };
                        return self.min_max(&d, op, ty, &sa, &sb);
                    }
                    FBinOp::MinNum => return self.min_max_num(&d, ty, *a, *b, "minimum", "0x7FF0000000000000"),
                    FBinOp::MaxNum => return self.min_max_num(&d, ty, *a, *b, "maximum", "0xFFF0000000000000"),
                };
                let s = format!("{d} = {name} {ty} {}, {}", self.v(*a), self.v(*b));
                self.line(s);
            }
            Op::FUn(op, a) => {
                let ty = self.ty(*a);
                let name = match op {
                    FUnOp::Neg => {
                        let s = format!("{d} = fneg {}", self.tv(*a));
                        return self.line(s);
                    }
                    FUnOp::RecipEst => return self.estimate(&d, "rt_frecpe", *a),
                    FUnOp::RsqrtEst => return self.estimate(&d, "rt_frsqrte", *a),
                    FUnOp::Abs => "fabs",
                    FUnOp::Sqrt => "sqrt",
                    FUnOp::Round(RoundMode::NearestEven) => "roundeven",
                    FUnOp::Round(RoundMode::NearestAway) => "round",
                    FUnOp::Round(RoundMode::Up) => "ceil",
                    FUnOp::Round(RoundMode::Down) => "floor",
                    FUnOp::Round(RoundMode::Zero) => "trunc",
                };
                self.call_same(&d, name, ty, &[*a]);
            }
            Op::Fma(a, b, c) => {
                let ty = self.ty(*a);
                self.call_same(&d, "fma", ty, &[*a, *b, *c]);
            }
            Op::FCmp(p, a, b) => {
                let pred = match p {
                    FPred::Eq => "oeq",
                    FPred::Lt => "olt",
                    FPred::Le => "ole",
                    FPred::Gt => "ogt",
                    FPred::Ge => "oge",
                    FPred::Une => "une",
                    FPred::Uno => "uno",
                };
                let s = format!("{d} = fcmp {pred} {}, {}", self.tv(*a), self.v(*b));
                self.line(s);
            }
            Op::Splat(v) => {
                let ty = self.f.ty(dst.unwrap());
                let t = self.t();
                let s = format!("{t} = insertelement {ty} poison, {}, i64 0", self.tv(*v));
                self.line(s);
                let n = ty.lanes();
                self.line(format!("{d} = shufflevector {ty} {t}, {ty} poison, <{n} x i32> zeroinitializer"));
            }
            Op::Extract(v, i) => {
                let s = format!("{d} = extractelement {}, i64 {i}", self.tv(*v));
                self.line(s);
            }
            Op::Insert(vec, v, i) => {
                let s = format!("{d} = insertelement {}, {}, i64 {i}", self.tv(*vec), self.tv(*v));
                self.line(s);
            }
            Op::Shuffle(a, b, idx) => {
                let m: Vec<String> = idx.iter().map(|i| format!("i32 {i}")).collect();
                let s = format!(
                    "{d} = shufflevector {}, {}, <{} x i32> <{}>",
                    self.tv(*a),
                    self.tv(*b),
                    idx.len(),
                    m.join(", ")
                );
                self.line(s);
            }
            Op::Load(a) => {
                let ty = self.f.ty(dst.unwrap());
                let p = self.t();
                let s = format!("{p} = inttoptr i64 {} to ptr", self.v(*a));
                self.line(s);
                // A load in a loop that never writes memory is a poll for another thread: LLVM
                // would hoist it and spin forever on the first value.
                let vol = if self.poll { "volatile " } else { "" };
                self.line(format!("{d} = load {vol}{ty}, ptr {p}, align 1"));
            }
            Op::Store(a, v) => {
                let ty = self.ty(*v);
                let p = self.t();
                let s = format!("{p} = inttoptr i64 {} to ptr", self.v(*a));
                self.line(s);
                let s = format!("store {ty} {}, ptr {p}, align 1", self.v(*v));
                self.line(s);
            }
            Op::AtomicLoad(a, o) => {
                assert!(!matches!(o, Ord::Release | Ord::AcqRel), "atomic load with {o:?}");
                let ty = self.f.ty(dst.unwrap());
                let p = self.ptr(*a);
                self.line(format!("{d} = load atomic {ty}, ptr {p} {}, align {}", ord(*o), ty.bits() / 8));
            }
            Op::AtomicStore(a, v, o) => {
                assert!(!matches!(o, Ord::Acquire | Ord::AcqRel), "atomic store with {o:?}");
                let ty = self.ty(*v);
                let p = self.ptr(*a);
                let s = format!("store atomic {ty} {}, ptr {p} {}, align {}", self.v(*v), ord(*o), ty.bits() / 8);
                self.line(s);
            }
            Op::Rmw(op, a, v, o) => {
                let ty = self.ty(*v);
                let name = match op {
                    RmwOp::Xchg => "xchg",
                    RmwOp::Add => "add",
                    RmwOp::And => "and",
                    RmwOp::Or => "or",
                    RmwOp::Xor => "xor",
                    RmwOp::Smax => "max",
                    RmwOp::Smin => "min",
                    RmwOp::Umax => "umax",
                    RmwOp::Umin => "umin",
                };
                let p = self.ptr(*a);
                let s =
                    format!("{d} = atomicrmw {name} ptr {p}, {ty} {} {}, align {}", self.v(*v), ord(*o), ty.bits() / 8);
                self.line(s);
            }
            Op::Cmpxchg(a, e, n, o) => {
                let ty = self.ty(*e);
                let p = self.ptr(*a);
                let pair = self.t();
                let s = format!(
                    "{pair} = cmpxchg ptr {p}, {ty} {}, {ty} {} {} {}, align {}",
                    self.v(*e),
                    self.v(*n),
                    ord(*o),
                    fail_ord(*o),
                    ty.bits() / 8
                );
                self.line(s);
                self.line(format!("{d} = extractvalue {{ {ty}, i1 }} {pair}, 0"));
            }
            Op::Fence => self.line("fence seq_cst"),
            Op::Call(t, r) => {
                self.spill(Sync::BeforeCall);
                self.call_target(*t, false);
                self.check_return(*r);
                self.reload(Sync::AfterCall);
            }
            Op::CallIndirect(v, r) => {
                self.spill(Sync::BeforeCall);
                let fp = self.t();
                let s = format!("{fp} = call ptr @rt_lookup(ptr %c, i64 {})", self.v(*v));
                self.line(s);
                self.line(format!("call void {fp}(ptr %c)"));
                self.check_return(*r);
                self.reload(Sync::AfterCall);
            }
            Op::Svc { imm, pc } => {
                self.spill(Sync::All);
                self.line(format!("call void @rt_svc(ptr %c, i32 {imm}, i64 {})", *pc as i64));
                self.reload(Sync::All);
            }
            Op::SysRead(r) => match *r {
                SYS_FPCR | SYS_FPSR => {
                    let off = if *r == SYS_FPCR { OFF_FPCR } else { OFF_FPSR };
                    let (p, x) = (self.t(), self.t());
                    self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {off}"));
                    self.line(format!("{x} = load i32, ptr {p}"));
                    self.line(format!("{d} = zext i32 {x} to i64"));
                }
                SYS_TPIDR_EL0 | SYS_TPIDRRO_EL0 => {
                    let off = if *r == SYS_TPIDR_EL0 { OFF_TPIDR } else { OFF_TPIDRRO };
                    let p = self.t();
                    self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {off}"));
                    self.line(format!("{d} = load i64, ptr {p}"));
                }
                _ => self.line(format!("{d} = call i64 @rt_sysread(ptr %c, i32 {r})")),
            },
            Op::Helper(id, args) => {
                // Operands in slots 1..=3 as i128, the result in slot 0.
                for (i, &a) in args.iter().enumerate() {
                    let ty = self.ty(a);
                    let x = self.widen_i128(a, ty);
                    let p = self.t();
                    self.line(format!("{p} = getelementptr inbounds [4 x i128], ptr %helper, i64 0, i64 {}", i + 1));
                    self.line(format!("store i128 {x}, ptr {p}, align 16"));
                }
                self.line(format!("call void @rt_helper(ptr %c, i32 {id}, ptr %helper)"));
                let r = self.t();
                self.line(format!("{r} = load i128, ptr %helper, align 16"));
                let ty = self.ty(dst.unwrap());
                self.narrow_i128(&d, &r, ty);
            }
            Op::SysWrite(r, v) => {
                let val = self.v(*v);
                if *r == SYS_FPSR {
                    let (p, x) = (self.t(), self.t());
                    self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {OFF_FPSR}"));
                    self.line(format!("{x} = trunc i64 {val} to i32"));
                    self.line(format!("store i32 {x}, ptr {p}"));
                } else if *r == SYS_TPIDR_EL0 {
                    let p = self.t();
                    self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {OFF_TPIDR}"));
                    self.line(format!("store i64 {val}, ptr {p}"));
                } else {
                    self.line(format!("call void @rt_syswrite(ptr %c, i32 {r}, i64 {val})"));
                }
            }
        }
    }

    /// After a call: if the callee returned anywhere but `ret`, leave without writing guest
    /// state back (see `gir::Op::Call`).
    fn check_return(&mut self, ret: u64) {
        let (p, pc, ok) = (self.t(), self.t(), self.t());
        self.tmp += 1;
        let n = self.tmp;
        self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {OFF_PC}"));
        self.line(format!("{pc} = load i64, ptr {p}, align 8"));
        self.line(format!("{ok} = icmp eq i64 {pc}, {}", ret as i64));
        self.line(format!("br i1 {ok}, label %rk{n}, label %ru{n}, !prof !0"));
        self.m.out.push_str(&format!("ru{n}:\n  ret void\nrk{n}:\n"));
    }

    fn tail_indirect(&mut self, v: Val) {
        self.spill(Sync::All);
        let fp = self.t();
        let s = format!("{fp} = call ptr @rt_lookup(ptr %c, i64 {})", self.v(v));
        self.line(s);
        self.line(format!("musttail call void {fp}(ptr %c)"));
        self.line("ret void");
    }

    fn term(&mut self, t: &Term) {
        match t {
            Term::Open => panic!("unterminated block in {}", self.f.name),
            Term::Br(b) => self.line(format!("br label %b{}", b.0)),
            Term::CondBr(c, a, b) => {
                let s = format!("br i1 {}, label %b{}, label %b{}", self.v(*c), a.0, b.0);
                self.line(s);
            }
            Term::Ret(v) => {
                self.spill(Sync::Return);
                let p = self.t();
                self.line(format!("{p} = getelementptr inbounds i8, ptr %c, i64 {OFF_PC}"));
                let s = format!("store i64 {}, ptr {p}, align 8", self.v(*v));
                self.line(s);
                self.line("ret void");
            }
            Term::TailCall(a) => {
                self.spill(Sync::All);
                self.call_target(*a, true);
                self.line("ret void");
            }
            Term::TailIndirect(v) => self.tail_indirect(*v),
            Term::Switch(v, cases) => {
                self.tmp += 1;
                let dflt = format!("sw{}", self.tmp);
                let mut s = format!("switch i64 {}, label %{dflt} [", self.v(*v));
                for (a, b) in cases {
                    s.push_str(&format!(" i64 {}, label %b{}", *a as i64, b.0));
                }
                s.push_str(" ]");
                self.line(s);
                self.m.out.push_str(&format!("{dflt}:\n"));
                self.tail_indirect(*v);
            }
            Term::Trap { pc, why } => {
                self.spill(Sync::All);
                self.m.strings.push(why.clone());
                let id = self.m.strings.len() - 1;
                self.line(format!("call void @rt_trap(ptr %c, i64 {}, ptr @.str.{id})", *pc as i64));
                self.line("unreachable");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gir::Builder;

    /// x0 = x19 + 1; call; x19 = x0; set the flags; return.
    fn sample() -> Function {
        let mut f = Function::new(0x1000, "f");
        f.add_block(0x1000);
        let mut b = Builder::new(f);
        let x = b.get(Loc::X(19));
        let one = b.konst(Ty::I64, 1);
        let y = b.add(x, one);
        b.set(Loc::X(0), y);
        b.call(0x2000, 0x1004);
        let r = b.get(Loc::X(0));
        b.set(Loc::X(19), r);
        let t = b.konst(Ty::I1, 1);
        b.set(Loc::Z, t);
        let lr = b.get(Loc::X(30));
        b.terminate(Term::Ret(lr));
        b.finish()
    }

    /// The body between the call and the next block or return, and before the call.
    fn around_call(sync: SyncPolicy) -> (String, String) {
        let meta = ModuleMeta {
            entry: 0x1000,
            image_path: String::new(),
            miss_log: String::new(),
            sync,
            platform_config: Vec::new(),
            hooks: BTreeMap::new(),
        };
        let text = emit_module(&[sample()], &meta);
        let body = text.split("b0:").nth(1).unwrap();
        let (before, after) = body.split_once("@rt_lookup(ptr %c, i64 8192)").unwrap();
        // The call checks where the callee returned to and unwinds, untouched, if not 0x1004.
        let (check, after) = after.split_once("\nrk").unwrap();
        assert!(check.contains("icmp eq i64") && check.contains(", 4100") && check.ends_with("ret void"));
        let ret = after.split("ret void").next().unwrap();
        assert!(ret.contains("i64 256"), "the return records its target in pc");
        (before.to_string(), ret.to_string())
    }

    #[test]
    fn sync_policy() {
        let (before, after) = around_call(SyncPolicy::default());
        for n in ["x0", "x19", "zf"] {
            assert!(before.contains(&format!("ptr %p.{n}")), "full sync spills {n}");
        }
        assert!(after.contains("load i64, ptr %p.x19"), "full sync reloads x19");

        let kept: BTreeSet<Loc> = [Loc::X(19), Loc::Z].into_iter().collect();
        let abi = SyncPolicy { call_unread: kept.clone(), call_kept: kept, ret_dead: [Loc::Z].into_iter().collect() };
        let (before, after) = around_call(abi);
        assert!(before.contains("store i64") && before.contains("ptr %p.x0"), "x0 is an argument");
        assert!(!before.contains("ptr %p.x19") && !before.contains("ptr %p.zf"));
        assert!(after.contains("load i64, ptr %p.x0"), "x0 is reloaded");
        assert!(!after.contains("load i64, ptr %p.x19"), "x19 is kept");
        // At the return: x19 written back, the flags not.
        assert!(after.contains("ptr %p.x19") && !after.contains("ptr %p.zf"));
    }

    #[test]
    fn entry_hook() {
        let meta = ModuleMeta {
            entry: 0x1000,
            image_path: String::new(),
            miss_log: String::new(),
            sync: SyncPolicy::default(),
            platform_config: Vec::new(),
            hooks: [(0x1000, "game_hook".to_string())].into_iter().collect(),
        };
        let text = emit_module(&[sample()], &meta);
        assert!(text.contains("declare void @game_hook(ptr)"));
        // Before the body reads the registers, so the hook can change them.
        let entry = text.split("define hidden void @f_1000").nth(1).unwrap().split("b0:").next().unwrap();
        let (before, after) = entry.split_once("call void @game_hook(ptr %c)").expect("hook called on entry");
        assert!(!before.contains("load i64, ptr %p.") && after.contains("load i64, ptr %p.x19"));
    }
}
