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

/// Value types. Integers have no signedness; floating point is IEEE 754 binary16/32/64. A vector
/// is up to 128 bits of lanes; operations on vectors act lane by lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ty {
    I1,
    I8,
    I16,
    I32,
    I64,
    I128,
    F16,
    F32,
    F64,
    Vec(Elem, u8),
}

/// A vector lane type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Elem {
    I1,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Elem {
    pub fn ty(self) -> Ty {
        match self {
            Elem::I1 => Ty::I1,
            Elem::I8 => Ty::I8,
            Elem::I16 => Ty::I16,
            Elem::I32 => Ty::I32,
            Elem::I64 => Ty::I64,
            Elem::F16 => Ty::F16,
            Elem::F32 => Ty::F32,
            Elem::F64 => Ty::F64,
        }
    }

    pub fn bits(self) -> u32 {
        self.ty().bits()
    }
}

impl Ty {
    pub fn bits(self) -> u32 {
        match self {
            Ty::I1 => 1,
            Ty::I8 => 8,
            Ty::I16 | Ty::F16 => 16,
            Ty::I32 | Ty::F32 => 32,
            Ty::I64 | Ty::F64 => 64,
            Ty::I128 => 128,
            Ty::Vec(e, n) => e.bits() * n as u32,
        }
    }

    /// The integer type of this many bits.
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

    /// The floating-point type of this many bits.
    pub fn float(bits: u32) -> Ty {
        match bits {
            16 => Ty::F16,
            32 => Ty::F32,
            64 => Ty::F64,
            _ => panic!("GIR has no {bits}-bit floating-point type"),
        }
    }

    /// `lanes` lanes of `e`, or `e` itself for one lane.
    pub fn vec(e: Elem, lanes: u32) -> Ty {
        if lanes == 1 { e.ty() } else { Ty::Vec(e, lanes as u8) }
    }

    pub fn mask(self) -> u128 {
        let b = self.bits();
        if b == 128 { u128::MAX } else { (1u128 << b) - 1 }
    }

    pub fn is_int(self) -> bool {
        matches!(self, Ty::I1 | Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }

    /// The lane type (the type itself for scalars).
    pub fn scalar(self) -> Ty {
        match self {
            Ty::Vec(e, _) => e.ty(),
            t => t,
        }
    }

    pub fn lanes(self) -> u32 {
        match self {
            Ty::Vec(_, n) => n as u32,
            _ => 1,
        }
    }

    pub fn elem(self) -> Elem {
        match self.scalar() {
            Ty::I1 => Elem::I1,
            Ty::I8 => Elem::I8,
            Ty::I16 => Elem::I16,
            Ty::I32 => Elem::I32,
            Ty::I64 => Elem::I64,
            Ty::F16 => Elem::F16,
            Ty::F32 => Elem::F32,
            Ty::F64 => Elem::F64,
            t => panic!("{t} is not a lane type"),
        }
    }

    /// The same shape with lanes of `e`.
    pub fn with_elem(self, e: Elem) -> Ty {
        Ty::vec(e, self.lanes())
    }

    /// The name LLVM uses in intrinsic suffixes (`i32`, `f64`, `v4f32`).
    pub fn mangle(self) -> String {
        match self {
            Ty::Vec(e, n) => format!("v{n}{}", e.ty().mangle()),
            Ty::F16 => "f16".into(),
            Ty::F32 => "f32".into(),
            Ty::F64 => "f64".into(),
            t => format!("i{}", t.bits()),
        }
    }
}

/// The LLVM spelling (`i32`, `float`, `<4 x float>`), which the GIR text form uses too.
impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Ty::F16 => write!(f, "half"),
            Ty::F32 => write!(f, "float"),
            Ty::F64 => write!(f, "double"),
            Ty::Vec(e, n) => write!(f, "<{n} x {}>", e.ty()),
            t => write!(f, "i{}", t.bits()),
        }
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
    /// SIMD and floating-point register V0..V31, as 16 bytes.
    Q(u8),
}

/// The type of a SIMD and floating-point register location.
pub const VREG: Ty = Ty::Vec(Elem::I8, 16);

impl Loc {
    pub fn ty(self) -> Ty {
        match self {
            Loc::X(_) | Loc::Sp | Loc::ExclAddr => Ty::I64,
            Loc::N | Loc::Z | Loc::C | Loc::V => Ty::I1,
            Loc::ExclVal => Ty::I128,
            Loc::Q(_) => VREG,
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
            Loc::Q(n) => write!(f, "q{n}"),
        }
    }
}

/// What the source ABI lets code generation leave out when it syncs guest state with the context
/// around calls and at returns. The default (all empty) syncs every location a function uses;
/// supervisor calls, tail calls and traps always do.
#[derive(Clone, Debug, Default)]
pub struct SyncPolicy {
    /// Not written to the context before a call: the callee reads them only to save and restore
    /// them, or not at all.
    pub call_unread: BTreeSet<Loc>,
    /// Not reloaded after a call: the callee preserves them, or they are undefined after it.
    pub call_kept: BTreeSet<Loc>,
    /// Not written to the context at a return: undefined after a call.
    pub ret_dead: BTreeSet<Loc>,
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
    Smin,
    Smax,
    Umin,
    Umax,
    /// Saturating add and subtract.
    SaddSat,
    UaddSat,
    SsubSat,
    UsubSat,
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

/// Conversions; the result type is the instruction's type. Vectors convert lane by lane and keep
/// their lane count, except `Bitcast`, which only keeps the total width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    Zext,
    Sext,
    Trunc,
    Bitcast,
    FpExt,
    FpTrunc,
    SiToFp,
    UiToFp,
    /// Float to integer, rounding toward zero; out-of-range values saturate, NaN gives 0.
    FpToSiSat,
    FpToUiSat,
}

/// Floating-point arithmetic. All of it rounds to nearest, ties to even, with subnormals kept
/// (the GIR FP mode); NaN results are some quiet NaN, payload unspecified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FBinOp {
    Add,
    Sub,
    Mul,
    Div,
    /// IEEE 754-2019 minimum / maximum: NaN if either is NaN, -0 < +0.
    Min,
    Max,
    /// minNum / maxNum: a quiet NaN operand loses to a number.
    MinNum,
    MaxNum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FUnOp {
    Neg,
    Abs,
    Sqrt,
    /// Round to an integral value.
    Round(RoundMode),
    /// Arm's reciprocal and reciprocal square root estimates (FRECPE / FRSQRTE), bit exact.
    RecipEst,
    RsqrtEst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundMode {
    NearestEven,
    NearestAway,
    Up,
    Down,
    Zero,
}

/// Floating-point comparisons: ordered (false if either is NaN) except `Une` and `Uno`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FPred {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    /// Unordered or not equal.
    Une,
    /// Either is NaN.
    Uno,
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
    FBin(FBinOp, Val, Val),
    FUn(FUnOp, Val),
    /// a * b + c with one rounding.
    Fma(Val, Val, Val),
    /// Compare; vectors give a vector of i1.
    FCmp(FPred, Val, Val),
    /// A vector with every lane set to the scalar.
    Splat(Val),
    Extract(Val, u8),
    Insert(Val, Val, u8),
    /// Lanes picked from the concatenation of two vectors of the same type (a's lanes first);
    /// the result has one lane per index.
    Shuffle(Val, Val, Vec<u8>),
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
    /// Call the guest function at this address; the second operand is the return address the
    /// call set up. All guest state is visible to the callee. If the callee returns anywhere
    /// else (a hand-made return address, a longjmp), this function leaves at once without
    /// writing guest state back: the context's `pc` holds where the guest went, and a caller
    /// further up whose own return address matches carries on (the outermost one dispatches).
    Call(u64, u64),
    CallIndirect(Val, u64),
    /// A supervisor call, handled by the source platform pack. All guest state is visible.
    Svc {
        imm: u32,
        pc: u64,
    },
    /// Read / write a system register (front-end specific encoding).
    SysRead(u32),
    SysWrite(u32, Val),
    /// A pure function of up to three operands of at most 128 bits, computed by the runtime on
    /// behalf of the front end (front-end specific numbering): instructions with no GIR
    /// expression worth having, such as AES rounds or CRC32.
    Helper(u32, Vec<Val>),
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
    /// Return to the address in the value; the runtime keeps it in the context's `pc` so the
    /// caller can check it (see [`Op::Call`]).
    Ret(Val),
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
        assert!(ty.scalar().is_int(), "{op:?} of {ty}");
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
        assert!(ty.scalar().is_int(), "{op:?} of {ty}");
        self.emit(ty, Op::Un(op, a))
    }

    pub fn not(&mut self, a: Val) -> Val {
        self.un(UnOp::Not, a)
    }

    /// Integer compare: i1, or a vector of i1 for vectors.
    pub fn cmp(&mut self, p: Pred, a: Val, b: Val) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "cmp {p:?}: operand types differ");
        assert!(ty.scalar().is_int(), "cmp {p:?} of {ty}");
        self.emit(ty.with_elem(Elem::I1), Op::Cmp(p, a, b))
    }

    pub fn cmp_k(&mut self, p: Pred, a: Val, k: u128) -> Val {
        let ty = self.ty(a);
        let kv = self.konst(ty, k);
        self.cmp(p, a, kv)
    }

    /// `c` is i1, or for vectors a vector of i1 choosing lane by lane.
    pub fn select(&mut self, c: Val, a: Val, b: Val) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "select: arm types differ");
        let ct = self.ty(c);
        assert!(ct == Ty::I1 || ct == ty.with_elem(Elem::I1), "select of {ty} on {ct}");
        self.emit(ty, Op::Select(c, a, b))
    }

    /// Any conversion; same-type conversions are dropped.
    pub fn cast(&mut self, k: Cast, v: Val, to: Ty) -> Val {
        let from = self.ty(v);
        if from == to && matches!(k, Cast::Zext | Cast::Sext | Cast::Trunc | Cast::Bitcast) {
            return v;
        }
        let (fs, ts) = (from.scalar(), to.scalar());
        let ok = match k {
            Cast::Bitcast => from.bits() == to.bits(),
            _ if from.lanes() != to.lanes() => false,
            Cast::Zext | Cast::Sext => fs.is_int() && ts.is_int() && fs.bits() < ts.bits(),
            Cast::Trunc => fs.is_int() && ts.is_int() && fs.bits() > ts.bits(),
            Cast::FpExt => fs.is_float() && ts.is_float() && fs.bits() < ts.bits(),
            Cast::FpTrunc => fs.is_float() && ts.is_float() && fs.bits() > ts.bits(),
            Cast::SiToFp | Cast::UiToFp => fs.is_int() && ts.is_float(),
            Cast::FpToSiSat | Cast::FpToUiSat => fs.is_float() && ts.is_int(),
        };
        assert!(ok, "{k:?} {from} to {to}");
        self.emit(to, Op::Cast(k, v))
    }

    pub fn zext(&mut self, v: Val, to: Ty) -> Val {
        self.cast(Cast::Zext, v, to)
    }

    pub fn sext(&mut self, v: Val, to: Ty) -> Val {
        self.cast(Cast::Sext, v, to)
    }

    pub fn trunc(&mut self, v: Val, to: Ty) -> Val {
        self.cast(Cast::Trunc, v, to)
    }

    pub fn bitcast(&mut self, v: Val, to: Ty) -> Val {
        self.cast(Cast::Bitcast, v, to)
    }

    pub fn fbin(&mut self, op: FBinOp, a: Val, b: Val) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "{op:?}: operand types differ");
        assert!(ty.scalar().is_float(), "{op:?} of {ty}");
        self.emit(ty, Op::FBin(op, a, b))
    }

    pub fn fun(&mut self, op: FUnOp, a: Val) -> Val {
        let ty = self.ty(a);
        assert!(ty.scalar().is_float(), "{op:?} of {ty}");
        self.emit(ty, Op::FUn(op, a))
    }

    pub fn fma(&mut self, a: Val, b: Val, c: Val) -> Val {
        let ty = self.ty(a);
        assert!(ty == self.ty(b) && ty == self.ty(c) && ty.scalar().is_float(), "fma of {ty}");
        self.emit(ty, Op::Fma(a, b, c))
    }

    pub fn fcmp(&mut self, p: FPred, a: Val, b: Val) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "fcmp {p:?}: operand types differ");
        assert!(ty.scalar().is_float(), "fcmp {p:?} of {ty}");
        self.emit(ty.with_elem(Elem::I1), Op::FCmp(p, a, b))
    }

    pub fn splat(&mut self, v: Val, lanes: u32) -> Val {
        let ty = self.ty(v);
        assert!(lanes > 1, "splat to {lanes} lanes");
        self.emit(Ty::vec(ty.elem(), lanes), Op::Splat(v))
    }

    pub fn extract(&mut self, v: Val, lane: u32) -> Val {
        let ty = self.ty(v);
        assert!(lane < ty.lanes() && ty.lanes() > 1, "extract lane {lane} of {ty}");
        self.emit(ty.scalar(), Op::Extract(v, lane as u8))
    }

    pub fn insert(&mut self, vec: Val, v: Val, lane: u32) -> Val {
        let ty = self.ty(vec);
        assert!(lane < ty.lanes() && ty.lanes() > 1, "insert lane {lane} of {ty}");
        assert_eq!(ty.scalar(), self.ty(v), "insert: lane type differs");
        self.emit(ty, Op::Insert(vec, v, lane as u8))
    }

    pub fn shuffle(&mut self, a: Val, b: Val, idx: Vec<u8>) -> Val {
        let ty = self.ty(a);
        assert_eq!(ty, self.ty(b), "shuffle: operand types differ");
        assert!(ty.lanes() > 1 && idx.len() > 1, "shuffle of {ty}");
        assert!(idx.iter().all(|&i| (i as u32) < 2 * ty.lanes()), "shuffle index out of range");
        let rt = Ty::vec(ty.elem(), idx.len() as u32);
        assert!(rt.bits() <= 128, "shuffle result wider than 128 bits");
        self.emit(rt, Op::Shuffle(a, b, idx))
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

    pub fn call(&mut self, target: u64, ret: u64) {
        self.push(None, Op::Call(target, ret));
    }

    pub fn call_indirect(&mut self, target: Val, ret: u64) {
        assert_eq!(self.ty(target), Ty::I64);
        self.push(None, Op::CallIndirect(target, ret));
    }

    pub fn svc(&mut self, imm: u32, pc: u64) {
        self.push(None, Op::Svc { imm, pc });
    }

    pub fn helper(&mut self, id: u32, args: &[Val], ty: Ty) -> Val {
        assert!(args.len() <= 3, "helper {id:#x}: more than three operands");
        for &a in args {
            assert!(self.ty(a).bits() <= 128, "helper {id:#x}: operand wider than 128 bits");
        }
        assert!(ty.bits() <= 128 && ty != Ty::I1, "helper {id:#x} returning {ty}");
        self.emit(ty, Op::Helper(id, args.to_vec()))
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
                    Op::FBin(op, a, b) => write!(f, "f{op:?} {a}, {b}")?,
                    Op::FUn(op, a) => write!(f, "f{op:?} {a}")?,
                    Op::Fma(a, b, c) => write!(f, "fma {a}, {b}, {c}")?,
                    Op::FCmp(p, a, b) => write!(f, "fcmp.{p:?} {a}, {b}")?,
                    Op::Splat(v) => write!(f, "splat {v}")?,
                    Op::Extract(v, i) => write!(f, "extract {v}, {i}")?,
                    Op::Insert(v, x, i) => write!(f, "insert {v}, {x}, {i}")?,
                    Op::Shuffle(a, b, idx) => write!(f, "shuffle {a}, {b}, {idx:?}")?,
                    Op::Load(a) => write!(f, "load {a}")?,
                    Op::Store(a, v) => write!(f, "store {a}, {v}")?,
                    Op::AtomicLoad(a, o) => write!(f, "load.atomic.{o:?} {a}")?,
                    Op::AtomicStore(a, v, o) => write!(f, "store.atomic.{o:?} {a}, {v}")?,
                    Op::Rmw(op, a, v, o) => write!(f, "rmw.{op:?}.{o:?} {a}, {v}")?,
                    Op::Cmpxchg(a, e, n, o) => write!(f, "cmpxchg.{o:?} {a}, {e}, {n}")?,
                    Op::Fence => write!(f, "fence")?,
                    Op::Call(t, r) => write!(f, "call {t:#x} ret {r:#x}")?,
                    Op::CallIndirect(v, r) => write!(f, "call_indirect {v} ret {r:#x}")?,
                    Op::Svc { imm, pc } => write!(f, "svc {imm:#x} @{pc:#x}")?,
                    Op::SysRead(r) => write!(f, "sysread {r:#x}")?,
                    Op::SysWrite(r, v) => write!(f, "syswrite {r:#x}, {v}")?,
                    Op::Helper(id, args) => {
                        let a: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                        write!(f, "helper {id:#x}({})", a.join(", "))?
                    }
                }
                writeln!(f)?;
            }
            match &b.term {
                Term::Open => writeln!(f, "    <open>")?,
                Term::Br(t) => writeln!(f, "    br {t}")?,
                Term::CondBr(c, t, e) => writeln!(f, "    br {c}, {t}, {e}")?,
                Term::Ret(v) => writeln!(f, "    ret {v}")?,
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
