//! Guest IR (GIR): the shared representation every CPU front end lifts into and every code
//! generator lowers from.
//!
//! A function is a list of blocks. Values are SSA and local to the block that defines them; guest
//! state (registers, flags) is read and written through `Get` / `Set` of a [`Loc`], and the code
//! generator decides where that state lives (C locals promoted to registers, synced with the guest
//! context only where something else can observe it). Guest memory is explicit loads and stores at
//! guest addresses, which are host addresses.

pub mod abi;

use std::collections::BTreeSet;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ty {
    I1,
    I8,
    I16,
    I32,
    I64,
    I128,
}

impl Ty {
    pub fn bits(self) -> u32 {
        match self {
            Ty::I1 => 1,
            Ty::I8 => 8,
            Ty::I16 => 16,
            Ty::I32 => 32,
            Ty::I64 => 64,
            Ty::I128 => 128,
        }
    }

    pub fn from_bits(bits: u32) -> Ty {
        match bits {
            1 => Ty::I1,
            8 => Ty::I8,
            16 => Ty::I16,
            32 => Ty::I32,
            64 => Ty::I64,
            128 => Ty::I128,
            _ => panic!("GIR has no {bits}-bit integer type"),
        }
    }

    pub fn from_bytes(bytes: u32) -> Ty {
        Ty::from_bits(bytes * 8)
    }

    pub fn mask(self) -> u128 {
        if self == Ty::I128 { u128::MAX } else { (1u128 << self.bits()) - 1 }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "i{}", self.bits())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Val(pub u32);

impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

/// A piece of guest CPU state. AArch64 for now; other front ends add their own locations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Loc {
    /// General register X0..X30.
    X(u8),
    Sp,
    N,
    Z,
    C,
    V,
    /// The exclusive monitor: the address of the last load-exclusive (all ones: none) ...
    ExclAddr,
    /// ... and the value it loaded, zero-extended (128 bits for 64-bit pairs).
    ExclVal,
}

impl Loc {
    pub fn ty(self) -> Ty {
        match self {
            Loc::X(_) | Loc::Sp | Loc::ExclAddr => Ty::I64,
            Loc::N | Loc::Z | Loc::C | Loc::V => Ty::I1,
            Loc::ExclVal => Ty::I128,
        }
    }
}

impl fmt::Display for Loc {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Loc::X(n) => write!(f, "x{n}"),
            Loc::Sp => write!(f, "sp"),
            Loc::N => write!(f, "nf"),
            Loc::Z => write!(f, "zf"),
            Loc::C => write!(f, "cf"),
            Loc::V => write!(f, "vf"),
            Loc::ExclAddr => write!(f, "excl_addr"),
            Loc::ExclVal => write!(f, "excl_val"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    /// Shift amounts must be below the width (front ends mask them).
    Shl,
    Lshr,
    Ashr,
    /// Unsigned division with Arm semantics: x / 0 = 0.
    UDiv,
    /// Signed division with Arm semantics: x / 0 = 0, MIN / -1 = MIN.
    SDiv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Not,
    /// Count leading zeros; defined for 0 (= width).
    Clz,
    /// Reverse the bit order.
    Rbit,
    Bswap,
    Popcnt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pred {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// Memory order of an atomic access, with the C++ / LLVM meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ord {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

/// Atomic read-modify-write operations; all return the old value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmwOp {
    Xchg,
    Add,
    And,
    Or,
    Xor,
    Smax,
    Smin,
    Umax,
    Umin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    Zext,
    Sext,
    Trunc,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Const(u128),
    Get(Loc),
    Set(Loc, Val),
    Bin(BinOp, Val, Val),
    Un(UnOp, Val),
    Cmp(Pred, Val, Val),
    Select(Val, Val, Val),
    Cast(Cast, Val),
    /// Funnel shift right: the low half of (a:b) >> (c mod width).
    Fshr(Val, Val, Val),
    Load(Val),
    Store(Val, Val),
    /// Single-copy atomic load / store; the address must be aligned to the access size.
    AtomicLoad(Val, Ord),
    AtomicStore(Val, Val, Ord),
    /// Atomic read-modify-write of memory at the address; the result is the old value.
    Rmw(RmwOp, Val, Val, Ord),
    /// Atomic compare-and-exchange (address, expected, new); the result is the old value, and
    /// the store happened if it equals the expected value.
    Cmpxchg(Val, Val, Val, Ord),
    Fence,
    /// Call the guest function at this address. All guest state is visible to the callee.
    Call(u64),
    CallIndirect(Val),
    /// A supervisor call, handled by the source platform pack. All guest state is visible.
    Svc {
        imm: u32,
        pc: u64,
    },
    /// Read / write a system register (front-end specific encoding).
    SysRead(u32),
    SysWrite(u32, Val),
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub dst: Option<Val>,
    pub op: Op,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// Not terminated yet (only while building).
    Open,
    Br(BlockId),
    CondBr(Val, BlockId, BlockId),
    Ret,
    TailCall(u64),
    TailIndirect(Val),
    /// An indirect branch with known in-function targets (a resolved jump table): go to the case
    /// whose guest address equals the value, otherwise leave the function as `TailIndirect`.
    Switch(Val, Vec<(u64, BlockId)>),
    Trap {
        pc: u64,
        why: String,
    },
}

#[derive(Clone, Debug)]
pub struct Block {
    pub addr: u64,
    pub insts: Vec<Inst>,
    pub term: Term,
}

#[derive(Clone, Copy, Debug)]
pub struct ValInfo {
    pub ty: Ty,
    pub konst: Option<u128>,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub addr: u64,
    pub name: String,
    pub blocks: Vec<Block>,
    pub vals: Vec<ValInfo>,
}

impl Function {
    pub fn new(addr: u64, name: impl Into<String>) -> Self {
        Function { addr, name: name.into(), blocks: Vec::new(), vals: Vec::new() }
    }

    pub fn ty(&self, v: Val) -> Ty {
        self.vals[v.0 as usize].ty
    }

    pub fn konst(&self, v: Val) -> Option<u128> {
        self.vals[v.0 as usize].konst
    }

    pub fn add_block(&mut self, addr: u64) -> BlockId {
        self.blocks.push(Block { addr, insts: Vec::new(), term: Term::Open });
        BlockId(self.blocks.len() as u32 - 1)
    }

    /// Every guest location this function reads or writes.
    pub fn locs_used(&self) -> BTreeSet<Loc> {
        let mut s = BTreeSet::new();
        for b in &self.blocks {
            for i in &b.insts {
                match i.op {
                    Op::Get(l) | Op::Set(l, _) => {
                        s.insert(l);
                    }
                    _ => {}
                }
            }
        }
        s
    }

    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}

/// Builds a function block by block, checking types as it goes.
pub struct Builder {
    pub f: Function,
    pub cur: BlockId,
}

impl Builder {
    pub fn new(f: Function) -> Self {
        Builder { f, cur: BlockId(0) }
    }

    pub fn finish(self) -> Function {
        for (i, b) in self.f.blocks.iter().enumerate() {
            assert!(b.term != Term::Open, "block b{i} of {} is not terminated", self.f.name);
        }
        self.f
    }

    pub fn switch_to(&mut self, b: BlockId) {
        self.cur = b;
    }

    pub fn is_open(&self) -> bool {
        self.f.blocks[self.cur.0 as usize].term == Term::Open
    }

    pub fn terminate(&mut self, t: Term) {
        let b = &mut self.f.blocks[self.cur.0 as usize];
        assert!(b.term == Term::Open, "block {} terminated twice", self.cur);
        b.term = t;
    }

    pub fn ty(&self, v: Val) -> Ty {
        self.f.ty(v)
    }

    fn new_val(&mut self, ty: Ty, konst: Option<u128>) -> Val {
        self.f.vals.push(ValInfo { ty, konst });
        Val(self.f.vals.len() as u32 - 1)
    }

    fn push(&mut self, dst: Option<Val>, op: Op) {
        self.f.blocks[self.cur.0 as usize].insts.push(Inst { dst, op });
    }

    fn emit(&mut self, ty: Ty, op: Op) -> Val {
        let v = self.new_val(ty, None);
        self.push(Some(v), op);
        v
    }

    pub fn konst(&mut self, ty: Ty, v: u128) -> Val {
        let v = v & ty.mask();
        let id = self.new_val(ty, Some(v));
        self.push(Some(id), Op::Const(v));
        id
    }

    pub fn get(&mut self, l: Loc) -> Val {
        self.emit(l.ty(), Op::Get(l))
    }

    pub fn set(&mut self, l: Loc, v: Val) {
        assert_eq!(self.ty(v), l.ty(), "set {l}: type mismatch");
        self.push(None, Op::Set(l, v));
    }

    pub fn bin(&mut self, op: BinOp, a: Val, b: Val) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "{op:?}: operand types differ");
        self.emit(ty, Op::Bin(op, a, b))
    }

    pub fn add(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Add, a, b)
    }
    pub fn sub(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Sub, a, b)
    }
    pub fn mul(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Mul, a, b)
    }
    pub fn and(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::And, a, b)
    }
    pub fn or(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Or, a, b)
    }
    pub fn xor(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Xor, a, b)
    }
    pub fn shl(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Shl, a, b)
    }
    pub fn lshr(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Lshr, a, b)
    }
    pub fn ashr(&mut self, a: Val, b: Val) -> Val {
        self.bin(BinOp::Ashr, a, b)
    }

    /// Binary op with a constant right-hand side of the same type.
    pub fn bin_k(&mut self, op: BinOp, a: Val, k: u128) -> Val {
        let ty = self.ty(a);
        let kv = self.konst(ty, k);
        self.bin(op, a, kv)
    }

    pub fn un(&mut self, op: UnOp, a: Val) -> Val {
        let ty = self.ty(a);
        self.emit(ty, Op::Un(op, a))
    }

    pub fn not(&mut self, a: Val) -> Val {
        self.un(UnOp::Not, a)
    }

    pub fn cmp(&mut self, p: Pred, a: Val, b: Val) -> Val {
        assert_eq!(self.ty(a), self.ty(b), "cmp {p:?}: operand types differ");
        self.emit(Ty::I1, Op::Cmp(p, a, b))
    }

    pub fn cmp_k(&mut self, p: Pred, a: Val, k: u128) -> Val {
        let ty = self.ty(a);
        let kv = self.konst(ty, k);
        self.cmp(p, a, kv)
    }

    pub fn select(&mut self, c: Val, a: Val, b: Val) -> Val {
        assert_eq!(self.ty(c), Ty::I1, "select condition must be i1");
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "select: arm types differ");
        self.emit(ty, Op::Select(c, a, b))
    }

    pub fn zext(&mut self, v: Val, to: Ty) -> Val {
        let from = self.ty(v);
        if from == to {
            return v;
        }
        assert!(from.bits() < to.bits(), "zext {from} to {to}");
        self.emit(to, Op::Cast(Cast::Zext, v))
    }

    pub fn sext(&mut self, v: Val, to: Ty) -> Val {
        let from = self.ty(v);
        if from == to {
            return v;
        }
        assert!(from.bits() < to.bits(), "sext {from} to {to}");
        self.emit(to, Op::Cast(Cast::Sext, v))
    }

    pub fn trunc(&mut self, v: Val, to: Ty) -> Val {
        let from = self.ty(v);
        if from == to {
            return v;
        }
        assert!(from.bits() > to.bits(), "trunc {from} to {to}");
        self.emit(to, Op::Cast(Cast::Trunc, v))
    }

    /// Zero-extend or truncate to `to`.
    pub fn resize(&mut self, v: Val, to: Ty) -> Val {
        if self.ty(v).bits() < to.bits() { self.zext(v, to) } else { self.trunc(v, to) }
    }

    pub fn fshr(&mut self, a: Val, b: Val, c: Val) -> Val {
        let ty = self.ty(a);
        assert!(ty == self.ty(b) && ty == self.ty(c), "fshr: operand types differ");
        self.emit(ty, Op::Fshr(a, b, c))
    }

    pub fn load(&mut self, ty: Ty, addr: Val) -> Val {
        assert_eq!(self.ty(addr), Ty::I64, "load address must be i64");
        self.emit(ty, Op::Load(addr))
    }

    pub fn store(&mut self, addr: Val, v: Val) {
        assert_eq!(self.ty(addr), Ty::I64, "store address must be i64");
        self.push(None, Op::Store(addr, v));
    }

    pub fn atomic_load(&mut self, ty: Ty, addr: Val, ord: Ord) -> Val {
        assert_eq!(self.ty(addr), Ty::I64, "load address must be i64");
        self.emit(ty, Op::AtomicLoad(addr, ord))
    }

    pub fn atomic_store(&mut self, addr: Val, v: Val, ord: Ord) {
        assert_eq!(self.ty(addr), Ty::I64, "store address must be i64");
        self.push(None, Op::AtomicStore(addr, v, ord));
    }

    pub fn rmw(&mut self, op: RmwOp, addr: Val, v: Val, ord: Ord) -> Val {
        assert_eq!(self.ty(addr), Ty::I64, "rmw address must be i64");
        let ty = self.ty(v);
        assert!(ty.bits() >= 8 && ty.bits() <= 64, "rmw of {ty}");
        self.emit(ty, Op::Rmw(op, addr, v, ord))
    }

    pub fn cmpxchg(&mut self, addr: Val, expected: Val, new: Val, ord: Ord) -> Val {
        assert_eq!(self.ty(addr), Ty::I64, "cmpxchg address must be i64");
        let ty = self.ty(expected);
        assert_eq!(ty, self.ty(new), "cmpxchg: operand types differ");
        assert!(ty.bits() >= 8, "cmpxchg of {ty}");
        self.emit(ty, Op::Cmpxchg(addr, expected, new, ord))
    }

    pub fn fence(&mut self) {
        self.push(None, Op::Fence);
    }

    pub fn call(&mut self, target: u64) {
        self.push(None, Op::Call(target));
    }

    pub fn call_indirect(&mut self, target: Val) {
        assert_eq!(self.ty(target), Ty::I64);
        self.push(None, Op::CallIndirect(target));
    }

    pub fn svc(&mut self, imm: u32, pc: u64) {
        self.push(None, Op::Svc { imm, pc });
    }

    pub fn sys_read(&mut self, reg: u32) -> Val {
        self.emit(Ty::I64, Op::SysRead(reg))
    }

    pub fn sys_write(&mut self, reg: u32, v: Val) {
        assert_eq!(self.ty(v), Ty::I64);
        self.push(None, Op::SysWrite(reg, v));
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "fn {} @{:#x} {{", self.name, self.addr)?;
        for (i, b) in self.blocks.iter().enumerate() {
            writeln!(f, "b{i}:  ; {:#x}", b.addr)?;
            for inst in &b.insts {
                write!(f, "    ")?;
                if let Some(d) = inst.dst {
                    write!(f, "{d}:{} = ", self.ty(d))?;
                }
                match &inst.op {
                    Op::Const(k) => write!(f, "const {k:#x}")?,
                    Op::Get(l) => write!(f, "get {l}")?,
                    Op::Set(l, v) => write!(f, "set {l}, {v}")?,
                    Op::Bin(op, a, b) => write!(f, "{op:?} {a}, {b}")?,
                    Op::Un(op, a) => write!(f, "{op:?} {a}")?,
                    Op::Cmp(p, a, b) => write!(f, "cmp.{p:?} {a}, {b}")?,
                    Op::Select(c, a, b) => write!(f, "select {c}, {a}, {b}")?,
                    Op::Cast(k, v) => write!(f, "{k:?} {v}")?,
                    Op::Fshr(a, b, c) => write!(f, "fshr {a}, {b}, {c}")?,
                    Op::Load(a) => write!(f, "load {a}")?,
                    Op::Store(a, v) => write!(f, "store {a}, {v}")?,
                    Op::AtomicLoad(a, o) => write!(f, "load.atomic.{o:?} {a}")?,
                    Op::AtomicStore(a, v, o) => write!(f, "store.atomic.{o:?} {a}, {v}")?,
                    Op::Rmw(op, a, v, o) => write!(f, "rmw.{op:?}.{o:?} {a}, {v}")?,
                    Op::Cmpxchg(a, e, n, o) => write!(f, "cmpxchg.{o:?} {a}, {e}, {n}")?,
                    Op::Fence => write!(f, "fence")?,
                    Op::Call(t) => write!(f, "call {t:#x}")?,
                    Op::CallIndirect(v) => write!(f, "call_indirect {v}")?,
                    Op::Svc { imm, pc } => write!(f, "svc {imm:#x} @{pc:#x}")?,
                    Op::SysRead(r) => write!(f, "sysread {r:#x}")?,
                    Op::SysWrite(r, v) => write!(f, "syswrite {r:#x}, {v}")?,
                }
                writeln!(f)?;
            }
            match &b.term {
                Term::Open => writeln!(f, "    <open>")?,
                Term::Br(t) => writeln!(f, "    br {t}")?,
                Term::CondBr(c, t, e) => writeln!(f, "    br {c}, {t}, {e}")?,
                Term::Ret => writeln!(f, "    ret")?,
                Term::TailCall(t) => writeln!(f, "    tailcall {t:#x}")?,
                Term::TailIndirect(v) => writeln!(f, "    tailcall_indirect {v}")?,
                Term::Switch(v, cases) => {
                    write!(f, "    switch {v} [")?;
                    for (i, (a, b)) in cases.iter().enumerate() {
                        write!(f, "{}{a:#x}: {b}", if i == 0 { "" } else { ", " })?;
                    }
                    writeln!(f, "] else tailcall_indirect")?
                }
                Term::Trap { pc, why } => writeln!(f, "    trap @{pc:#x}: {why}")?,
            }
        }
        writeln!(f, "}}")
    }
}
