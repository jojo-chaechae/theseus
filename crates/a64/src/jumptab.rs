//! Jump table resolution for `br xN`.
//!
//! Compilers lower a dense `switch` to a bounds check, a table load and an indirect branch:
//!
//! ```text
//!     cmp   w0, #11          ; or subs x8, x8, #11 (at -O0, through a stack slot)
//!     b.hi  default
//!     adrp  x9, table ; add x9, x9, :lo12:table
//!     adr   x10, anchor
//!     ldrb  w11, [x9, x8]    ; or ldrh / ldrsw [.., lsl #2]
//!     add   x10, x10, x11, lsl #2
//!     br    x10
//! ```
//!
//! The resolver runs a forward dataflow over the code of the function discovered so far. Values
//! are symbolic expressions over the registers at function entry; where control flow joins with
//! different values for a register, the register becomes an opaque value named after the join
//! point, which keeps loops finite and keeps equal things equal. A conditional branch after a
//! compare with a constant gives its successors a bound on the compared value (`b.hi` falls
//! through with `x <= n`, `b.ls` branches with it, likewise `b.hs`/`b.lo`). At the `br`, the
//! target is evaluated for every index in the bound, reading table entries from the image.
//! Traversal and resolution alternate until no new targets appear.
//!
//! This only feeds discovery: the lifted `br` still compares the real target against the found
//! cases at run time and leaves the function through `rt_lookup` when none matches, so a wrong
//! guess costs code size, never correctness.

use crate::decode::*;
use crate::lift::Code;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// Dataflow block visits per function before giving up.
const MAX_VISITS: usize = 200_000;
/// Larger tables are refused (and left to `rt_lookup`).
const MAX_ENTRIES: u64 = 4096;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum E {
    /// A register's value at function entry (31 = SP).
    Sym(u8),
    /// A register's value at a join point where the incoming values differ.
    Phi(u64, u8),
    Const(u64),
    Add(Rc<E>, Rc<E>),
    Sub(Rc<E>, Rc<E>),
    Shl(Rc<E>, u32),
    Lshr(Rc<E>, u32),
    Ashr(Rc<E>, u32),
    And(Rc<E>, Rc<E>),
    /// Keep the low `bits`, extend to 64 (signed or not).
    Ext(Rc<E>, u32, bool),
    /// Little-endian load of `size` bytes, zero-extended.
    Load(Rc<E>, u32),
    Unknown,
}

type X = Rc<E>;

fn k(v: u64) -> X {
    Rc::new(E::Const(v))
}

fn unknown() -> X {
    Rc::new(E::Unknown)
}

fn ext_val(v: u64, bits: u32, signed: bool) -> u64 {
    if bits >= 64 {
        return v;
    }
    let m = (1u64 << bits) - 1;
    let v = v & m;
    if signed && v >> (bits - 1) & 1 == 1 { v | !m } else { v }
}

fn ext(a: X, bits: u32, signed: bool) -> X {
    if bits >= 64 {
        return a;
    }
    match &*a {
        E::Unknown => a,
        E::Const(v) => k(ext_val(*v, bits, signed)),
        // An extension of something already no wider than `bits` (zero-extended, or of the same
        // signedness) changes nothing.
        E::Ext(_, b2, s2) if *b2 < bits && !*s2 || *b2 <= bits && *s2 == signed => a,
        E::Load(_, size) if size * 8 < bits || size * 8 == bits && !signed => a,
        _ => Rc::new(E::Ext(a, bits, signed)),
    }
}

fn add(a: X, b: X) -> X {
    match (&*a, &*b) {
        (E::Unknown, _) | (_, E::Unknown) => unknown(),
        (E::Const(x), E::Const(y)) => k(x.wrapping_add(*y)),
        (_, E::Const(0)) => a,
        (E::Const(0), _) => b,
        (E::Add(p, q), E::Const(y)) => match &**q {
            E::Const(x) => add(p.clone(), k(x.wrapping_add(*y))),
            _ => Rc::new(E::Add(a, b)),
        },
        _ => Rc::new(E::Add(a, b)),
    }
}

fn sub(a: X, b: X) -> X {
    match &*b {
        E::Const(y) => add(a, k(y.wrapping_neg())),
        E::Unknown => unknown(),
        _ if matches!(*a, E::Unknown) => unknown(),
        _ => Rc::new(E::Sub(a, b)),
    }
}

fn shl(a: X, n: u32) -> X {
    match &*a {
        _ if n == 0 => a,
        E::Unknown => a,
        E::Const(v) => k(v.wrapping_shl(n)),
        _ => Rc::new(E::Shl(a, n)),
    }
}

/// Symbolic machine state.
#[derive(Clone, PartialEq)]
struct State {
    regs: [X; 32],
    /// Stores to addresses the walk computed, for forwarding to later loads (spills at -O0).
    mem: BTreeMap<Rc<E>, (X, u32)>,
    /// The last compare: (lhs, rhs) of `subs`.
    flags: Option<(X, X)>,
    /// The last bound passed: index expression and number of entries.
    bound: Option<(X, u64)>,
}

impl State {
    fn new() -> Self {
        State {
            regs: std::array::from_fn(|i| Rc::new(E::Sym(i as u8))),
            mem: BTreeMap::new(),
            flags: None,
            bound: None,
        }
    }

    fn get(&self, r: Reg, sf: bool) -> X {
        let v = match r {
            Reg::X(n) => self.regs[n as usize].clone(),
            Reg::Sp => self.regs[31].clone(),
            Reg::Zr => k(0),
        };
        if sf { v } else { ext(v, 32, false) }
    }

    fn set(&mut self, r: Reg, v: X, sf: bool) {
        let v = if sf { v } else { ext(v, 32, false) };
        match r {
            Reg::X(n) => self.regs[n as usize] = v,
            Reg::Sp => self.regs[31] = v,
            Reg::Zr => {}
        }
    }

    fn clobber(&mut self, r: Reg) {
        self.set(r, unknown(), true);
    }

    fn extended(&self, rm: Reg, e: Extend, amount: u32) -> X {
        let (bits, signed) = e.source();
        shl(ext(self.get(rm, true), bits, signed), amount)
    }

    fn shifted(&self, rm: Reg, sf: bool, sh: Shift, amount: u32) -> X {
        let v = self.get(rm, sf);
        match sh {
            Shift::Lsl => shl(v, amount),
            Shift::Lsr if amount == 0 => v,
            Shift::Lsr => Rc::new(E::Lshr(v, amount)),
            Shift::Asr if amount == 0 => v,
            Shift::Asr if sf => Rc::new(E::Ashr(v, amount)),
            Shift::Asr => Rc::new(E::Ashr(ext(v, 32, true), amount)),
            Shift::Ror => unknown(),
        }
    }

    fn address(&mut self, a: &Addr) -> X {
        match *a {
            Addr::Imm { base, off, mode } => {
                let b = self.get(base, true);
                let sum = add(b.clone(), k(off as u64));
                match mode {
                    IdxMode::Offset => sum,
                    IdxMode::Pre => {
                        self.set(base, sum.clone(), true);
                        sum
                    }
                    IdxMode::Post => {
                        self.set(base, sum, true);
                        b
                    }
                }
            }
            Addr::Reg { base, rm, ext: e, shift } => add(self.get(base, true), self.extended(rm, e, shift as u32)),
            Addr::Lit(t) => k(t),
        }
    }

    fn load(&self, addr: X, size: u32) -> X {
        if let Some((v, ssize)) = self.mem.get(&addr)
            && *ssize >= size
        {
            return ext(v.clone(), size * 8, false);
        }
        if matches!(*addr, E::Unknown) { unknown() } else { Rc::new(E::Load(addr, size)) }
    }

    fn store(&mut self, addr: X, v: X, size: u32) {
        if matches!(*addr, E::Unknown) {
            // Could alias anything.
            self.mem.clear();
        } else {
            self.mem.insert(addr, (v, size));
        }
    }

    /// The states on the taken and the fall-through edge of `b.<cond>`.
    fn branch(&self, cond: u32) -> (State, State) {
        let (mut taken, mut fall) = (self.clone(), self.clone());
        if let Some((lhs, rhs)) = &self.flags
            && let E::Const(n) = **rhs
        {
            let b = |e: Option<u64>| e.map(|e| (lhs.clone(), e));
            match cond {
                8 => fall.bound = b(n.checked_add(1)).or(fall.bound), // HI not taken: lhs <= n
                9 => taken.bound = b(n.checked_add(1)).or(taken.bound), // LS taken: lhs <= n
                2 => fall.bound = b(Some(n)).or(fall.bound),          // HS not taken: lhs < n
                3 => taken.bound = b(Some(n)).or(taken.bound),        // LO taken: lhs < n
                _ => {}
            }
        }
        (taken, fall)
    }

    /// Merge another incoming state at the join point `at`.
    fn join(&self, o: &State, at: u64) -> State {
        let regs = std::array::from_fn(|i| {
            if self.regs[i] == o.regs[i] { self.regs[i].clone() } else { Rc::new(E::Phi(at, i as u8)) }
        });
        let mem =
            self.mem.iter().filter(|(a, v)| o.mem.get(*a) == Some(*v)).map(|(a, v)| (a.clone(), v.clone())).collect();
        let same = |a: &Option<(X, X)>, b: &Option<(X, X)>| if a == b { a.clone() } else { None };
        let flags = same(&self.flags, &o.flags);
        let bound = if self.bound == o.bound { self.bound.clone() } else { None };
        State { regs, mem, flags, bound }
    }

    fn step(&mut self, k_: &Kind) {
        match *k_ {
            Kind::Adr { rd, target } => self.set(rd, k(target), true),
            Kind::AddSubImm { sf, sub: s, setflags, rd, rn, imm } => {
                let a = self.get(rn, sf);
                let r = if s { sub(a.clone(), k(imm)) } else { add(a.clone(), k(imm)) };
                self.flags = (setflags && s).then(|| (a, k(imm)));
                self.set(rd, r, sf);
            }
            Kind::AddSubReg { sf, sub: s, setflags, rd, rn, rm, shift, amount } => {
                let a = self.get(rn, sf);
                let b = self.shifted(rm, sf, shift, amount);
                let r = if s { sub(a.clone(), b.clone()) } else { add(a.clone(), b.clone()) };
                self.flags = (setflags && s).then_some((a, b));
                self.set(rd, r, sf);
            }
            Kind::AddSubExt { sf, sub: s, setflags, rd, rn, rm, ext: e, amount } => {
                let a = self.get(rn, sf);
                let b = self.extended(rm, e, amount);
                let r = if s { sub(a.clone(), b.clone()) } else { add(a.clone(), b.clone()) };
                self.flags = (setflags && s).then_some((a, b));
                self.set(rd, r, sf);
            }
            Kind::MovWide { sf, op, rd, imm16, shift } => {
                let v = imm16 << shift;
                let r = match op {
                    MovOp::Z => k(v),
                    MovOp::N => k(!v),
                    MovOp::K => match &*self.get(rd, sf) {
                        E::Const(old) => k(old & !(0xffff << shift) | v),
                        _ => unknown(),
                    },
                };
                self.set(rd, r, sf);
            }
            Kind::LogicReg {
                sf,
                op: LogicOp::Orr,
                invert: false,
                setflags: false,
                rd,
                rn: Reg::Zr,
                rm,
                shift,
                amount,
            } => {
                let v = self.shifted(rm, sf, shift, amount);
                self.set(rd, v, sf);
            }
            Kind::LogicImm { sf, op: LogicOp::And, setflags, rd, rn, imm } => {
                let a = self.get(rn, sf);
                let r = match imm {
                    0xff => ext(a, 8, false),
                    0xffff => ext(a, 16, false),
                    0xffff_ffff => ext(a, 32, false),
                    _ => Rc::new(E::And(a, k(imm))),
                };
                if setflags {
                    self.flags = None;
                }
                self.set(rd, r, sf);
            }
            Kind::Bitfield { sf, op, rd, rn, immr, imms } if op != BfOp::Bfm => {
                let size = if sf { 64 } else { 32 };
                let a = self.get(rn, sf);
                let signed = op == BfOp::Sbfm;
                let r = if imms >= immr {
                    // xBFX: extract imms-immr+1 bits starting at immr.
                    let shifted = if immr == 0 { a } else { Rc::new(E::Lshr(a, immr)) };
                    ext(shifted, imms - immr + 1, signed)
                } else {
                    // xBFIZ / LSL: the low imms+1 bits moved up to size-immr.
                    shl(ext(a, imms + 1, signed), size - immr)
                };
                self.set(rd, r, sf);
            }
            Kind::Load { rt, size, ext: le, addr } => {
                let a = self.address(&addr);
                let v = self.load(a, size);
                let v = match le {
                    LoadExt::Zero => v,
                    LoadExt::Sign32 => ext(ext(v, size * 8, true), 32, false),
                    LoadExt::Sign64 => ext(v, size * 8, true),
                };
                self.set(rt, v, true);
            }
            Kind::Store { rt, size, addr } => {
                let a = self.address(&addr);
                let v = ext(self.get(rt, true), size * 8, false);
                self.store(a, v, size);
            }
            Kind::Pair { load, size, ext: _, rt, rt2, base, off, mode } => {
                let a = self.address(&Addr::Imm { base, off, mode });
                let a2 = add(a.clone(), k(size as u64));
                if load {
                    let v1 = self.load(a, size);
                    let v2 = self.load(a2, size);
                    self.set(rt, v1, true);
                    self.set(rt2, v2, true);
                } else {
                    let v1 = ext(self.get(rt, true), size * 8, false);
                    let v2 = ext(self.get(rt2, true), size * 8, false);
                    self.store(a, v1, size);
                    self.store(a2, v2, size);
                }
            }
            Kind::BCond { .. }
            | Kind::Cbz { .. }
            | Kind::Tbz { .. }
            | Kind::Hint
            | Kind::Prfm
            | Kind::Barrier
            | Kind::CacheMaint => {}
            Kind::B { link: true, .. } | Kind::Br { link: true, .. } | Kind::Svc { .. } => {
                for r in (0..=18).chain([30]) {
                    self.clobber(Reg::X(r));
                }
                self.mem.clear();
                self.flags = None;
            }
            _ => {
                // Anything else: forget whatever it may write.
                for r in dests(k_) {
                    self.clobber(r);
                }
                if writes_flags(k_) {
                    self.flags = None;
                }
                if writes_memory(k_) {
                    self.mem.clear();
                }
            }
        }
    }
}

fn writes_flags(k_: &Kind) -> bool {
    match *k_ {
        Kind::LogicImm { setflags, .. }
        | Kind::LogicReg { setflags, .. }
        | Kind::AddSubCarry { setflags, .. }
        | Kind::AddSubImm { setflags, .. }
        | Kind::AddSubReg { setflags, .. }
        | Kind::AddSubExt { setflags, .. } => setflags,
        Kind::CondCmp { .. } | Kind::Msr { .. } | Kind::Unknown => true,
        Kind::Simd(s) => s.writes_flags(),
        _ => false,
    }
}

/// Memory writes the evaluator does not model (atomics, and anything unknown).
fn writes_memory(k_: &Kind) -> bool {
    match k_ {
        Kind::Simd(s) => s.writes_memory(),
        _ => matches!(
            k_,
            Kind::StoreEx { .. } | Kind::StoreRel { .. } | Kind::Cas { .. } | Kind::Atomic { .. } | Kind::Unknown
        ),
    }
}

fn dests(k_: &Kind) -> Vec<Reg> {
    match *k_ {
        Kind::Adr { rd, .. }
        | Kind::AddSubImm { rd, .. }
        | Kind::LogicImm { rd, .. }
        | Kind::MovWide { rd, .. }
        | Kind::Bitfield { rd, .. }
        | Kind::Extr { rd, .. }
        | Kind::LogicReg { rd, .. }
        | Kind::AddSubReg { rd, .. }
        | Kind::AddSubExt { rd, .. }
        | Kind::AddSubCarry { rd, .. }
        | Kind::CondSel { rd, .. }
        | Kind::Dp1 { rd, .. }
        | Kind::Dp2 { rd, .. }
        | Kind::Dp3 { rd, .. }
        | Kind::Crc32 { rd, .. } => vec![rd],
        Kind::Mrs { rt, .. } | Kind::LoadAcq { rt, .. } | Kind::Atomic { rt, .. } => vec![rt],
        Kind::LoadEx { rt, rt2, .. } => [Some(rt), rt2].into_iter().flatten().collect(),
        Kind::StoreEx { rs, .. } | Kind::Cas { pair: false, rs, .. } => vec![rs],
        Kind::Cas { pair: true, rs, .. } => match rs {
            Reg::X(n) if n < 30 => vec![rs, Reg::X(n + 1)],
            _ => vec![rs],
        },
        Kind::CondCmp { .. } | Kind::Msr { .. } | Kind::StoreRel { .. } | Kind::Clrex => vec![],
        Kind::Simd(s) => s.gp_dests(),
        // Unknown: could write any register.
        _ => (0..31).map(Reg::X).chain([Reg::Sp]).collect(),
    }
}

/// Concrete evaluation with `idx` standing for the bound's index expression.
fn eval(e: &X, idx: &X, i: u64, code: &dyn Code) -> Option<u64> {
    if e == idx {
        return Some(i);
    }
    Some(match &**e {
        E::Sym(_) | E::Phi(..) | E::Unknown => return None,
        E::Const(v) => *v,
        E::Add(a, b) => eval(a, idx, i, code)?.wrapping_add(eval(b, idx, i, code)?),
        E::Sub(a, b) => eval(a, idx, i, code)?.wrapping_sub(eval(b, idx, i, code)?),
        E::Shl(a, n) => eval(a, idx, i, code)?.wrapping_shl(*n),
        E::Lshr(a, n) => eval(a, idx, i, code)?.wrapping_shr(*n),
        E::Ashr(a, n) => (eval(a, idx, i, code)? as i64).wrapping_shr(*n) as u64,
        E::And(a, b) => eval(a, idx, i, code)? & eval(b, idx, i, code)?,
        E::Ext(a, bits, signed) => ext_val(eval(a, idx, i, code)?, *bits, *signed),
        E::Load(a, size) => code.read_le(eval(a, idx, i, code)?, *size)?,
    })
}

/// Resolve the jump tables among the not yet resolved `br` instructions of a function.
/// `insns` holds its instructions decoded so far, `leaders` its block starts, `tables` the jump
/// tables already resolved (their targets are edges of the graph).
pub fn resolve_all(
    code: &dyn Code,
    entry: u64,
    insns: &BTreeMap<u64, Kind>,
    leaders: &BTreeSet<u64>,
    tables: &BTreeMap<u64, Vec<u64>>,
) -> BTreeMap<u64, Vec<u64>> {
    let open = |pc: &u64, k_: &Kind| matches!(k_, Kind::Br { link: false, .. }) && !tables.contains_key(pc);
    if !insns.iter().any(|(pc, k_)| open(pc, k_)) {
        return BTreeMap::new();
    }
    let mut ins: BTreeMap<u64, State> = BTreeMap::new();
    let mut at_br: BTreeMap<u64, State> = BTreeMap::new();
    let mut work: BTreeSet<u64> = BTreeSet::new();
    ins.insert(entry, State::new());
    work.insert(entry);
    let mut visits = 0;

    let flow = |ins: &mut BTreeMap<u64, State>, work: &mut BTreeSet<u64>, to: u64, st: State| {
        if !insns.contains_key(&to) {
            return; // another function (tail call) or unreadable
        }
        match ins.get(&to) {
            Some(old) => {
                let j = old.join(&st, to);
                if j != *old {
                    ins.insert(to, j);
                    work.insert(to);
                }
            }
            None => {
                ins.insert(to, st);
                work.insert(to);
            }
        }
    };

    while let Some(l) = work.pop_first() {
        visits += 1;
        if visits > MAX_VISITS {
            return BTreeMap::new();
        }
        let mut st = ins[&l].clone();
        let mut pc = l;
        while let Some(k_) = insns.get(&pc) {
            match *k_ {
                Kind::Br { link: false, .. } => {
                    for &t in tables.get(&pc).into_iter().flatten() {
                        flow(&mut ins, &mut work, t, st.clone());
                    }
                    at_br.insert(pc, st);
                    break;
                }
                Kind::B { link: false, target } => {
                    flow(&mut ins, &mut work, target, st);
                    break;
                }
                Kind::BCond { cond, target } => {
                    let (taken, fall) = st.branch(cond);
                    flow(&mut ins, &mut work, target, taken);
                    flow(&mut ins, &mut work, pc + 4, fall);
                    break;
                }
                Kind::Cbz { target, .. } | Kind::Tbz { target, .. } => {
                    flow(&mut ins, &mut work, target, st.clone());
                    flow(&mut ins, &mut work, pc + 4, st);
                    break;
                }
                Kind::Ret { .. } | Kind::Brk { .. } | Kind::Unknown => break,
                _ => {
                    st.step(k_);
                    pc += 4;
                    if leaders.contains(&pc) {
                        flow(&mut ins, &mut work, pc, st);
                        break;
                    }
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    for (pc, st) in at_br {
        if tables.contains_key(&pc) {
            continue;
        }
        let Some(&Kind::Br { rn, .. }) = insns.get(&pc) else { continue };
        if let Some(t) = targets(code, &st, rn) {
            out.insert(pc, t);
        }
    }
    out
}

fn targets(code: &dyn Code, st: &State, rn: Reg) -> Option<Vec<u64>> {
    let target = st.get(rn, true);
    let (idx, n) = st.bound.clone()?;
    if n == 0 || n > MAX_ENTRIES {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..n {
        let t = eval(&target, &idx, i, code)?;
        if t % 4 != 0 || code.read_u32(t).is_none() {
            return None;
        }
        if !out.contains(&t) {
            out.push(t);
        }
    }
    Some(out)
}
