//! AArch64 to GIR, one function at a time.

use crate::decode::*;
use gir::{BinOp, BlockId, Builder, Function, Loc, Ord, Pred, RmwOp, Term, Ty, UnOp, Val};
use std::collections::{BTreeMap, BTreeSet};

/// The memory tag: bits 59:56 of an address.
const TAG_MASK: u64 = 0x0f00_0000_0000_0000;

#[path = "lift_simd.rs"]
mod lift_simd;

/// Where the lifter reads instruction words from.
pub trait Code {
    /// Little-endian read of `size` (1, 2, 4 or 8) bytes.
    fn read_le(&self, addr: u64, size: u32) -> Option<u64>;

    fn read_u32(&self, addr: u64) -> Option<u32> {
        self.read_le(addr, 4).map(|v| v as u32)
    }
}

impl Code for image::Image {
    fn read_le(&self, addr: u64, size: u32) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b[..size as usize]).then(|| u64::from_le_bytes(b))
    }
}

/// The code reachable from a function entry, without leaving the function: a branch to another
/// known function start is a tail call, not part of this function.
#[derive(Debug, Default)]
pub struct Traversal {
    pub entry: u64,
    pub insns: BTreeMap<u64, Kind>,
    pub leaders: BTreeSet<u64>,
    /// Leaders that are other functions' entries (reached by a branch or by falling through).
    pub external: BTreeSet<u64>,
    /// Direct call targets (BL).
    pub calls: BTreeSet<u64>,
    /// Resolved jump tables: the `br` address and its targets.
    pub tables: BTreeMap<u64, Vec<u64>>,
}

pub fn traverse(code: &dyn Code, entry: u64, starts: &BTreeSet<u64>) -> Traversal {
    let mut t = Traversal { entry, ..Default::default() };
    t.leaders.insert(entry);
    let mut work = vec![entry];
    let mut seen = BTreeSet::new();

    fn add(t: &mut Traversal, work: &mut Vec<u64>, starts: &BTreeSet<u64>, target: u64) {
        t.leaders.insert(target);
        if target != t.entry && starts.contains(&target) {
            t.external.insert(target);
        } else {
            work.push(target);
        }
    }

    // Discovery and jump table resolution alternate until no new targets appear.
    loop {
        while let Some(start) = work.pop() {
            if !seen.insert(start) {
                continue;
            }
            let mut pc = start;
            loop {
                if t.insns.contains_key(&pc) {
                    if pc != start {
                        t.leaders.insert(pc);
                    }
                    break;
                }
                if pc != entry && starts.contains(&pc) {
                    t.leaders.insert(pc);
                    t.external.insert(pc);
                    break;
                }
                let Some(raw) = code.read_u32(pc) else { break };
                let k = decode(pc, raw);
                t.insns.insert(pc, k);
                match k {
                    Kind::B { target, link: false } => add(&mut t, &mut work, starts, target),
                    Kind::B { target, link: true } => {
                        t.calls.insert(target);
                    }
                    Kind::BCond { target, .. } | Kind::Cbz { target, .. } | Kind::Tbz { target, .. } => {
                        add(&mut t, &mut work, starts, target);
                        add(&mut t, &mut work, starts, pc + 4);
                    }
                    _ => {}
                }
                if k.ends_run() {
                    break;
                }
                pc += 4;
            }
        }
        let found = crate::jumptab::resolve_all(code, entry, &t.insns, &t.leaders, &t.tables);
        if found.is_empty() {
            break;
        }
        for (pc, targets) in found {
            for &x in &targets {
                add(&mut t, &mut work, starts, x);
            }
            t.tables.insert(pc, targets);
        }
    }
    t
}

pub fn lift_function(code: &dyn Code, entry: u64, name: &str, starts: &BTreeSet<u64>) -> Function {
    let t = traverse(code, entry, starts);
    let mut f = Function::new(entry, name);
    let mut ids = BTreeMap::new();
    ids.insert(entry, f.add_block(entry));
    for &l in &t.leaders {
        if l != entry {
            ids.insert(l, f.add_block(l));
        }
    }
    let mut lf = Lifter { b: Builder::new(f), ids: &ids, tables: &t.tables };
    for &l in &t.leaders {
        lf.b.switch_to(ids[&l]);
        if t.external.contains(&l) {
            lf.b.terminate(Term::TailCall(l));
            continue;
        }
        let mut pc = l;
        loop {
            let Some(k) = t.insns.get(&pc) else {
                lf.b.terminate(Term::Trap { pc, why: "no readable code here".into() });
                break;
            };
            lf.insn(pc, k);
            if !lf.b.is_open() {
                break;
            }
            let next = pc + 4;
            if let Some(&nb) = ids.get(&next) {
                lf.b.terminate(Term::Br(nb));
                break;
            }
            pc = next;
        }
    }
    lf.b.finish()
}

struct Lifter<'a> {
    b: Builder,
    ids: &'a BTreeMap<u64, BlockId>,
    tables: &'a BTreeMap<u64, Vec<u64>>,
}

fn atomic_ord(acq: bool, rel: bool) -> Ord {
    match (acq, rel) {
        (true, true) => Ord::SeqCst,
        (true, false) => Ord::Acquire,
        (false, true) => Ord::Release,
        (false, false) => Ord::Relaxed,
    }
}

/// The second register of an even-numbered pair (CASP); X30's partner is XZR.
fn next_reg(r: Reg) -> Reg {
    match r {
        Reg::X(30) => Reg::Zr,
        Reg::X(n) => Reg::X(n + 1),
        _ => unreachable!("CASP register pairs are even-numbered"),
    }
}

fn width(sf: bool) -> Ty {
    if sf { Ty::I64 } else { Ty::I32 }
}

fn ones(n: u32) -> u128 {
    if n >= 128 { u128::MAX } else { (1u128 << n) - 1 }
}

impl Lifter<'_> {
    fn block(&self, addr: u64) -> BlockId {
        self.ids[&addr]
    }

    fn k(&mut self, ty: Ty, v: u128) -> Val {
        self.b.konst(ty, v)
    }

    fn read(&mut self, r: Reg, sf: bool) -> Val {
        let ty = width(sf);
        let v = match r {
            Reg::Zr => return self.k(ty, 0),
            Reg::X(n) => self.b.get(Loc::X(n)),
            Reg::Sp => self.b.get(Loc::Sp),
        };
        self.b.trunc(v, ty)
    }

    /// Write a register; 32-bit values are zero-extended, as every W write is.
    fn write(&mut self, r: Reg, v: Val) {
        let v = self.b.zext(v, Ty::I64);
        match r {
            Reg::Zr => {}
            Reg::X(n) => self.b.set(Loc::X(n), v),
            Reg::Sp => self.b.set(Loc::Sp, v),
        }
    }

    fn shifted(&mut self, v: Val, shift: Shift, amount: u32) -> Val {
        if amount == 0 {
            return v;
        }
        let ty = self.b.ty(v);
        let a = self.k(ty, amount as u128);
        match shift {
            Shift::Lsl => self.b.shl(v, a),
            Shift::Lsr => self.b.lshr(v, a),
            Shift::Asr => self.b.ashr(v, a),
            Shift::Ror => self.b.fshr(v, v, a),
        }
    }

    fn extended(&mut self, rm: Reg, ext: Extend, amount: u32, ty: Ty) -> Val {
        let (src_bits, signed) = ext.source();
        let v = self.read(rm, true);
        let narrow = Ty::from_bits(src_bits.min(ty.bits()));
        let v = self.b.trunc(v, narrow);
        let v = if signed { self.b.sext(v, ty) } else { self.b.zext(v, ty) };
        self.shifted(v, Shift::Lsl, amount)
    }

    /// Arm's AddWithCarry: the result and N, Z, C, V.
    fn add_with_carry(&mut self, a: Val, b: Val, cin: Val) -> (Val, [Val; 4]) {
        let ty = self.b.ty(a);
        let wide = if ty == Ty::I64 { Ty::I128 } else { Ty::I64 };
        let c = self.b.zext(cin, ty);
        let ab = self.b.add(a, b);
        let res = self.b.add(ab, c);
        let n = self.b.cmp_k(Pred::Slt, res, 0);
        let z = self.b.cmp_k(Pred::Eq, res, 0);
        let (ua, ub, uc) = (self.b.zext(a, wide), self.b.zext(b, wide), self.b.zext(cin, wide));
        let us = self.b.add(ua, ub);
        let us = self.b.add(us, uc);
        let hi = self.b.bin_k(BinOp::Lshr, us, ty.bits() as u128);
        let carry = self.b.cmp_k(Pred::Ne, hi, 0);
        let (sa, sb) = (self.b.sext(a, wide), self.b.sext(b, wide));
        let ss = self.b.add(sa, sb);
        let ss = self.b.add(ss, uc);
        let sres = self.b.sext(res, wide);
        let ovf = self.b.cmp(Pred::Ne, ss, sres);
        (res, [n, z, carry, ovf])
    }

    fn set_flags(&mut self, f: [Val; 4]) {
        self.b.set(Loc::N, f[0]);
        self.b.set(Loc::Z, f[1]);
        self.b.set(Loc::C, f[2]);
        self.b.set(Loc::V, f[3]);
    }

    fn add_sub(&mut self, a: Val, b: Val, sub: bool, setflags: bool) -> Val {
        if !setflags {
            return if sub { self.b.sub(a, b) } else { self.b.add(a, b) };
        }
        let (b, cin) = if sub { (self.b.not(b), self.k(Ty::I1, 1)) } else { (b, self.k(Ty::I1, 0)) };
        let (res, f) = self.add_with_carry(a, b, cin);
        self.set_flags(f);
        res
    }

    fn logic_flags(&mut self, res: Val) {
        let n = self.b.cmp_k(Pred::Slt, res, 0);
        let z = self.b.cmp_k(Pred::Eq, res, 0);
        let zero = self.k(Ty::I1, 0);
        self.set_flags([n, z, zero, zero]);
    }

    fn logic(&mut self, op: LogicOp, a: Val, b: Val) -> Val {
        match op {
            LogicOp::And => self.b.and(a, b),
            LogicOp::Orr => self.b.or(a, b),
            LogicOp::Eor => self.b.xor(a, b),
        }
    }

    fn cond(&mut self, c: u32) -> Val {
        let base = match c >> 1 {
            0 => self.b.get(Loc::Z),
            1 => self.b.get(Loc::C),
            2 => self.b.get(Loc::N),
            3 => self.b.get(Loc::V),
            4 => {
                let cf = self.b.get(Loc::C);
                let zf = self.b.get(Loc::Z);
                let nz = self.b.not(zf);
                self.b.and(cf, nz)
            }
            5 => {
                let n = self.b.get(Loc::N);
                let v = self.b.get(Loc::V);
                self.b.cmp(Pred::Eq, n, v)
            }
            6 => {
                let n = self.b.get(Loc::N);
                let v = self.b.get(Loc::V);
                let ge = self.b.cmp(Pred::Eq, n, v);
                let zf = self.b.get(Loc::Z);
                let nz = self.b.not(zf);
                self.b.and(ge, nz)
            }
            _ => return self.k(Ty::I1, 1),
        };
        if c & 1 == 1 { self.b.not(base) } else { base }
    }

    /// The access address and the base write-back, if any.
    fn address(&mut self, a: &Addr) -> (Val, Option<(Reg, Val)>) {
        match *a {
            Addr::Imm { base, off, mode } => {
                let b = self.read(base, true);
                let o = self.k(Ty::I64, off as u64 as u128);
                let sum = self.b.add(b, o);
                match mode {
                    IdxMode::Offset => (sum, None),
                    IdxMode::Pre => (sum, Some((base, sum))),
                    IdxMode::Post => (b, Some((base, sum))),
                }
            }
            Addr::Reg { base, rm, ext, shift } => {
                let b = self.read(base, true);
                let idx = self.extended(rm, ext, shift as u32, Ty::I64);
                (self.b.add(b, idx), None)
            }
            Addr::Lit(t) => (self.k(Ty::I64, t as u128), None),
        }
    }

    fn load_ext(&mut self, size: u32, ext: LoadExt, addr: Val) -> Val {
        let v = self.b.load(Ty::from_bytes(size), addr);
        match ext {
            LoadExt::Zero => self.b.zext(v, Ty::I64),
            LoadExt::Sign32 => self.b.sext(v, Ty::I32),
            LoadExt::Sign64 => self.b.sext(v, Ty::I64),
        }
    }

    fn store_reg(&mut self, rt: Reg, size: u32, addr: Val) {
        let v = self.read(rt, true);
        let v = self.b.trunc(v, Ty::from_bytes(size));
        self.b.store(addr, v);
    }

    /// Two registers' low `size` bytes as one value, the first at the lower address.
    fn pair_val(&mut self, lo: Reg, hi: Reg, size: u32) -> Val {
        let (e, w) = (Ty::from_bytes(size), Ty::from_bytes(2 * size));
        let l = self.read(lo, true);
        let l = self.b.trunc(l, e);
        let l = self.b.zext(l, w);
        let h = self.read(hi, true);
        let h = self.b.trunc(h, e);
        let h = self.b.zext(h, w);
        let h = self.b.bin_k(BinOp::Shl, h, size as u128 * 8);
        self.b.or(l, h)
    }

    fn write_pair(&mut self, lo: Reg, hi: Reg, v: Val, size: u32) {
        let e = Ty::from_bytes(size);
        let l = self.b.trunc(v, e);
        let h = self.b.bin_k(BinOp::Lshr, v, size as u128 * 8);
        let h = self.b.trunc(h, e);
        self.write(lo, l);
        self.write(hi, h);
    }

    fn clear_monitor(&mut self) {
        let none = self.k(Ty::I64, u64::MAX as u128);
        self.b.set(Loc::ExclAddr, none);
    }

    /// STXR / STXP: the store happens only if the monitor holds this address and memory still holds
    /// the value the load-exclusive saw (a compare-and-exchange, so an intervening store of the same
    /// value goes unnoticed, as in QEMU). Status 0 on success, 1 on failure; the monitor is cleared.
    fn store_exclusive(&mut self, pc: u64, rel: bool, rs: Reg, addr: Val, v: Val) {
        let ea = self.b.get(Loc::ExclAddr);
        let same = self.b.cmp(Pred::Eq, addr, ea);
        let try_b = self.b.f.add_block(pc);
        let fail_b = self.b.f.add_block(pc);
        let cont = self.b.f.add_block(pc);
        self.b.terminate(Term::CondBr(same, try_b, fail_b));

        self.b.switch_to(try_b);
        let ev = self.b.get(Loc::ExclVal);
        let exp = self.b.trunc(ev, self.b.ty(v));
        let old = self.b.cmpxchg(addr, exp, v, if rel { Ord::SeqCst } else { Ord::Relaxed });
        let ok = self.b.cmp(Pred::Eq, old, exp);
        let (zero, one) = (self.k(Ty::I32, 0), self.k(Ty::I32, 1));
        let st = self.b.select(ok, zero, one);
        self.write(rs, st);
        self.b.terminate(Term::Br(cont));

        self.b.switch_to(fail_b);
        let one = self.k(Ty::I32, 1);
        self.write(rs, one);
        self.b.terminate(Term::Br(cont));

        self.b.switch_to(cont);
        self.clear_monitor();
    }

    fn insn(&mut self, pc: u64, k: &Kind) {
        match *k {
            Kind::Adr { rd, target } => {
                let v = self.k(Ty::I64, target as u128);
                self.write(rd, v);
            }
            Kind::AddSubImm { sf, sub, setflags, rd, rn, imm } => {
                let a = self.read(rn, sf);
                let b = self.k(width(sf), imm as u128);
                let r = self.add_sub(a, b, sub, setflags);
                self.write(rd, r);
            }
            Kind::LogicImm { sf, op, setflags, rd, rn, imm } => {
                let a = self.read(rn, sf);
                let b = self.k(width(sf), imm as u128);
                let r = self.logic(op, a, b);
                if setflags {
                    self.logic_flags(r);
                }
                self.write(rd, r);
            }
            Kind::MovWide { sf, op, rd, imm16, shift } => {
                let ty = width(sf);
                let v = (imm16 as u128) << shift;
                let r = match op {
                    MovOp::Z => self.k(ty, v),
                    MovOp::N => self.k(ty, !v),
                    MovOp::K => {
                        let old = self.read(rd, sf);
                        let kept = self.b.bin_k(BinOp::And, old, !(0xffffu128 << shift));
                        self.b.bin_k(BinOp::Or, kept, v)
                    }
                };
                self.write(rd, r);
            }
            Kind::Bitfield { sf, op, rd, rn, immr, imms } => {
                let ds = if sf { 64 } else { 32 };
                let src = self.read(rn, sf);
                let r = match op {
                    BfOp::Ubfm if imms >= immr => {
                        let v = self.b.bin_k(BinOp::Lshr, src, immr as u128);
                        self.b.bin_k(BinOp::And, v, ones(imms - immr + 1))
                    }
                    BfOp::Ubfm => {
                        let v = self.b.bin_k(BinOp::And, src, ones(imms + 1));
                        self.b.bin_k(BinOp::Shl, v, (ds - immr) as u128)
                    }
                    BfOp::Sbfm if imms >= immr => {
                        let t = self.b.bin_k(BinOp::Shl, src, (ds - 1 - imms) as u128);
                        self.b.bin_k(BinOp::Ashr, t, (ds - 1 - imms + immr) as u128)
                    }
                    BfOp::Sbfm => {
                        let w = imms + 1;
                        let t = self.b.bin_k(BinOp::Shl, src, (ds - w) as u128);
                        let t = self.b.bin_k(BinOp::Ashr, t, (ds - w) as u128);
                        self.b.bin_k(BinOp::Shl, t, (ds - immr) as u128)
                    }
                    BfOp::Bfm => {
                        let dst = self.read(rd, sf);
                        let (field, mask) = if imms >= immr {
                            let w = imms - immr + 1;
                            let v = self.b.bin_k(BinOp::Lshr, src, immr as u128);
                            (self.b.bin_k(BinOp::And, v, ones(w)), ones(w))
                        } else {
                            let w = imms + 1;
                            let lsb = ds - immr;
                            let v = self.b.bin_k(BinOp::And, src, ones(w));
                            (self.b.bin_k(BinOp::Shl, v, lsb as u128), ones(w) << lsb)
                        };
                        let kept = self.b.bin_k(BinOp::And, dst, !mask);
                        self.b.or(kept, field)
                    }
                };
                self.write(rd, r);
            }
            Kind::Extr { sf, rd, rn, rm, lsb } => {
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let s = self.k(width(sf), lsb as u128);
                let r = self.b.fshr(a, b, s);
                self.write(rd, r);
            }

            Kind::B { target, link: false } => {
                let t = self.ids.get(&target).copied();
                match t {
                    Some(bb) => self.b.terminate(Term::Br(bb)),
                    None => self.b.terminate(Term::TailCall(target)),
                }
            }
            Kind::B { target, link: true } => {
                let ret = self.k(Ty::I64, (pc + 4) as u128);
                self.b.set(Loc::X(30), ret);
                self.b.call(target, pc + 4);
            }
            Kind::BCond { cond, target } => {
                let c = self.cond(cond);
                self.cond_branch(c, target, pc);
            }
            Kind::Cbz { sf, nz, rt, target } => {
                let v = self.read(rt, sf);
                let c = self.b.cmp_k(if nz { Pred::Ne } else { Pred::Eq }, v, 0);
                self.cond_branch(c, target, pc);
            }
            Kind::Tbz { nz, rt, bit, target } => {
                let v = self.read(rt, true);
                let m = self.b.bin_k(BinOp::And, v, 1u128 << bit);
                let c = self.b.cmp_k(if nz { Pred::Ne } else { Pred::Eq }, m, 0);
                self.cond_branch(c, target, pc);
            }
            Kind::Br { rn, link: false } => {
                let t = self.read(rn, true);
                match self.tables.get(&pc) {
                    Some(targets) => {
                        let cases = targets.iter().map(|&a| (a, self.block(a))).collect();
                        self.b.terminate(Term::Switch(t, cases));
                    }
                    None => self.b.terminate(Term::TailIndirect(t)),
                }
            }
            Kind::Br { rn, link: true } => {
                let t = self.read(rn, true);
                let ret = self.k(Ty::I64, (pc + 4) as u128);
                self.b.set(Loc::X(30), ret);
                self.b.call_indirect(t, pc + 4);
            }
            Kind::Ret { rn } => {
                let t = self.read(rn, true);
                self.b.terminate(Term::Ret(t));
            }
            Kind::Svc { imm } => self.b.svc(imm, pc),
            Kind::Brk { imm } => self.b.terminate(Term::Trap { pc, why: format!("brk #{imm:#x}") }),
            Kind::Hint | Kind::Prfm | Kind::CacheMaint => {}
            Kind::Crc32 { c, sz, rd, rn, rm } => {
                let acc = self.read(rn, false);
                let data = self.read(rm, sz == 3);
                let base = if c { crate::helpers::CRC32C } else { crate::helpers::CRC32 };
                let r = self.b.helper(base + sz, &[acc, data], Ty::I32);
                self.write(rd, r);
            }
            Kind::PacGa { rd, rn, rm } => {
                let a = self.read(rn, true);
                let b = self.read(rm, true);
                let r = self.b.helper(crate::helpers::PACGA, &[a, b], Ty::I64);
                self.write(rd, r);
            }
            Kind::TagStore { zero, granules, addr } => {
                let (a, wb) = self.address(&addr);
                if zero {
                    // The granule that holds the address is cleared; the tag is not stored.
                    let mask = self.k(Ty::I64, (!15u64) as u128);
                    let base = self.b.and(a, mask);
                    let z = self.k(Ty::I64, 0);
                    for i in 0..2 * granules {
                        let off = self.k(Ty::I64, 8 * i as u128);
                        let p = self.b.add(base, off);
                        self.b.store(p, z);
                    }
                }
                if let Some((base, nv)) = wb {
                    self.write(base, nv);
                }
            }
            Kind::TagLdg { rt } => {
                let v = self.read(rt, true);
                let mask = self.k(Ty::I64, (!TAG_MASK) as u128);
                let v = self.b.and(v, mask);
                self.write(rt, v);
            }
            Kind::TagIrg { rd, rn, rm, gmi } => {
                let n = self.read(rn, true);
                let r = if gmi {
                    // Rm | (1 << tag(Rn)).
                    let m = self.read(rm, true);
                    let s = self.k(Ty::I64, 56);
                    let t = self.b.lshr(n, s);
                    let nib = self.k(Ty::I64, 0xf);
                    let t = self.b.and(t, nib);
                    let one = self.k(Ty::I64, 1);
                    let bit = self.b.shl(one, t);
                    self.b.or(m, bit)
                } else {
                    // No tag is inserted, so the address is returned unchanged.
                    n
                };
                self.write(rd, r);
            }
            Kind::TagAddg { sub, rd, rn, off } => {
                let n = self.read(rn, true);
                let o = self.k(Ty::I64, off as u128);
                let moved = if sub { self.b.sub(n, o) } else { self.b.add(n, o) };
                let tag_mask = self.k(Ty::I64, TAG_MASK as u128);
                let tag = self.b.and(n, tag_mask);
                let addr_mask = self.k(Ty::I64, (!TAG_MASK) as u128);
                let addr = self.b.and(moved, addr_mask);
                let r = self.b.or(addr, tag);
                self.write(rd, r);
            }
            Kind::Barrier => self.b.fence(),
            Kind::Mrs { rt, sysreg } => {
                let v = if sysreg == sysreg::NZCV {
                    let mut acc = self.k(Ty::I64, 0);
                    for (i, l) in [Loc::N, Loc::Z, Loc::C, Loc::V].into_iter().enumerate() {
                        let f = self.b.get(l);
                        let f = self.b.zext(f, Ty::I64);
                        let f = self.b.bin_k(BinOp::Shl, f, 31 - i as u128);
                        acc = self.b.or(acc, f);
                    }
                    acc
                } else {
                    self.b.sys_read(sysreg)
                };
                self.write(rt, v);
            }
            Kind::Msr { sysreg, rt } => {
                let v = self.read(rt, true);
                if sysreg == sysreg::NZCV {
                    for (i, l) in [Loc::N, Loc::Z, Loc::C, Loc::V].into_iter().enumerate() {
                        let s = self.b.bin_k(BinOp::Lshr, v, 31 - i as u128);
                        let s = self.b.trunc(s, Ty::I1);
                        self.b.set(l, s);
                    }
                } else {
                    self.b.sys_write(sysreg, v);
                }
            }

            Kind::Load { rt, size, ext, addr } => {
                let (a, wb) = self.address(&addr);
                let v = self.load_ext(size, ext, a);
                self.write(rt, v);
                if let Some((base, nv)) = wb {
                    self.write(base, nv);
                }
            }
            Kind::Store { rt, size, addr } => {
                let (a, wb) = self.address(&addr);
                self.store_reg(rt, size, a);
                if let Some((base, nv)) = wb {
                    self.write(base, nv);
                }
            }
            Kind::LoadEx { size, acq, rt, rt2, rn } => {
                let a = self.read(rn, true);
                let v = match rt2 {
                    None => {
                        let ord = if acq { Ord::SeqCst } else { Ord::Relaxed };
                        let v = self.b.atomic_load(Ty::from_bytes(size), a, ord);
                        let x = self.b.zext(v, Ty::I64);
                        self.write(rt, x);
                        v
                    }
                    Some(rt2) => {
                        // Not one atomic access: the store-exclusive's compare-and-exchange of the
                        // whole pair rejects a torn read.
                        let v = self.b.load(Ty::from_bytes(2 * size), a);
                        if acq {
                            self.b.fence();
                        }
                        self.write_pair(rt, rt2, v, size);
                        v
                    }
                };
                let v = self.b.zext(v, Ty::I128);
                self.b.set(Loc::ExclVal, v);
                self.b.set(Loc::ExclAddr, a);
            }
            Kind::StoreEx { size, rel, rs, rt, rt2, rn } => {
                let a = self.read(rn, true);
                let v = match rt2 {
                    None => {
                        let v = self.read(rt, true);
                        self.b.trunc(v, Ty::from_bytes(size))
                    }
                    Some(rt2) => self.pair_val(rt, rt2, size),
                };
                self.store_exclusive(pc, rel, rs, a, v);
            }
            Kind::Clrex => self.clear_monitor(),
            Kind::LoadAcq { size, rcpc, rt, rn } => {
                let a = self.read(rn, true);
                // LDAR is RCsc: ordered after an earlier STLR, which C++ acquire does not give.
                let v = self.b.atomic_load(Ty::from_bytes(size), a, if rcpc { Ord::Acquire } else { Ord::SeqCst });
                let v = self.b.zext(v, Ty::I64);
                self.write(rt, v);
            }
            Kind::StoreRel { size, rt, rn } => {
                let a = self.read(rn, true);
                let v = self.read(rt, true);
                let v = self.b.trunc(v, Ty::from_bytes(size));
                self.b.atomic_store(a, v, Ord::SeqCst);
            }
            Kind::Cas { size, pair, acq, rel, rs, rt, rn } => {
                let a = self.read(rn, true);
                let ord = atomic_ord(acq, rel);
                if pair {
                    let (rs2, rt2) = (next_reg(rs), next_reg(rt));
                    let exp = self.pair_val(rs, rs2, size);
                    let new = self.pair_val(rt, rt2, size);
                    let old = self.b.cmpxchg(a, exp, new, ord);
                    self.write_pair(rs, rs2, old, size);
                } else {
                    let ty = Ty::from_bytes(size);
                    let exp = self.read(rs, true);
                    let exp = self.b.trunc(exp, ty);
                    let new = self.read(rt, true);
                    let new = self.b.trunc(new, ty);
                    let old = self.b.cmpxchg(a, exp, new, ord);
                    self.write(rs, old);
                }
            }
            Kind::Atomic { size, op, acq, rel, rs, rt, rn } => {
                let a = self.read(rn, true);
                let v = self.read(rs, true);
                let mut v = self.b.trunc(v, Ty::from_bytes(size));
                let op = match op {
                    AtomOp::Add => RmwOp::Add,
                    AtomOp::Clr => {
                        v = self.b.not(v);
                        RmwOp::And
                    }
                    AtomOp::Eor => RmwOp::Xor,
                    AtomOp::Set => RmwOp::Or,
                    AtomOp::Smax => RmwOp::Smax,
                    AtomOp::Smin => RmwOp::Smin,
                    AtomOp::Umax => RmwOp::Umax,
                    AtomOp::Umin => RmwOp::Umin,
                    AtomOp::Swp => RmwOp::Xchg,
                };
                let old = self.b.rmw(op, a, v, atomic_ord(acq, rel));
                self.write(rt, old);
            }
            Kind::Pair { load, size, ext, rt, rt2, base, off, mode } => {
                let (a, wb) = self.address(&Addr::Imm { base, off, mode });
                let a2 = self.b.bin_k(BinOp::Add, a, size as u128);
                if load {
                    let v1 = self.load_ext(size, ext, a);
                    let v2 = self.load_ext(size, ext, a2);
                    self.write(rt, v1);
                    self.write(rt2, v2);
                } else {
                    self.store_reg(rt, size, a);
                    self.store_reg(rt2, size, a2);
                }
                if let Some((base, nv)) = wb {
                    self.write(base, nv);
                }
            }

            Kind::LogicReg { sf, op, invert, setflags, rd, rn, rm, shift, amount } => {
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let b = self.shifted(b, shift, amount);
                let b = if invert { self.b.not(b) } else { b };
                let r = self.logic(op, a, b);
                if setflags {
                    self.logic_flags(r);
                }
                self.write(rd, r);
            }
            Kind::AddSubReg { sf, sub, setflags, rd, rn, rm, shift, amount } => {
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let b = self.shifted(b, shift, amount);
                let r = self.add_sub(a, b, sub, setflags);
                self.write(rd, r);
            }
            Kind::AddSubExt { sf, sub, setflags, rd, rn, rm, ext, amount } => {
                let a = self.read(rn, sf);
                let b = self.extended(rm, ext, amount, width(sf));
                let r = self.add_sub(a, b, sub, setflags);
                self.write(rd, r);
            }
            Kind::AddSubCarry { sf, sub, setflags, rd, rn, rm } => {
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let b = if sub { self.b.not(b) } else { b };
                let cin = self.b.get(Loc::C);
                let (r, f) = self.add_with_carry(a, b, cin);
                if setflags {
                    self.set_flags(f);
                }
                self.write(rd, r);
            }
            Kind::CondCmp { sf, sub, rn, op2, nzcv, cond } => {
                let c = self.cond(cond);
                let a = self.read(rn, sf);
                let b = match op2 {
                    Operand::Reg(r) => self.read(r, sf),
                    Operand::Imm(i) => self.k(width(sf), i as u128),
                };
                let (b, cin) = if sub { (self.b.not(b), self.k(Ty::I1, 1)) } else { (b, self.k(Ty::I1, 0)) };
                let (_, f) = self.add_with_carry(a, b, cin);
                for (i, l) in [Loc::N, Loc::Z, Loc::C, Loc::V].into_iter().enumerate() {
                    let fallback = self.k(Ty::I1, ((nzcv >> (3 - i)) & 1) as u128);
                    let v = self.b.select(c, f[i], fallback);
                    self.b.set(l, v);
                }
            }
            Kind::CondSel { sf, op, rd, rn, rm, cond } => {
                let c = self.cond(cond);
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let b = match op {
                    CsOp::Sel => b,
                    CsOp::Inc => self.b.bin_k(BinOp::Add, b, 1),
                    CsOp::Inv => self.b.not(b),
                    CsOp::Neg => {
                        let z = self.k(width(sf), 0);
                        self.b.sub(z, b)
                    }
                };
                let r = self.b.select(c, a, b);
                self.write(rd, r);
            }
            Kind::Dp1 { sf, op, rd, rn } => {
                let ty = width(sf);
                let a = self.read(rn, sf);
                let r = match op {
                    Dp1Op::Rbit => self.b.un(UnOp::Rbit, a),
                    Dp1Op::Rev => self.b.un(UnOp::Bswap, a),
                    Dp1Op::Rev32 => {
                        let s = self.b.un(UnOp::Bswap, a);
                        let k = self.k(ty, 32);
                        self.b.fshr(s, s, k)
                    }
                    Dp1Op::Rev16 => {
                        let m = 0x00ff_00ff_00ff_00ffu128 & ty.mask();
                        let lo = self.b.bin_k(BinOp::Lshr, a, 8);
                        let lo = self.b.bin_k(BinOp::And, lo, m);
                        let hi = self.b.bin_k(BinOp::Shl, a, 8);
                        let hi = self.b.bin_k(BinOp::And, hi, m << 8);
                        self.b.or(lo, hi)
                    }
                    Dp1Op::Clz => self.b.un(UnOp::Clz, a),
                    Dp1Op::Cls => {
                        let s = self.b.bin_k(BinOp::Ashr, a, 1);
                        let x = self.b.xor(a, s);
                        let c = self.b.un(UnOp::Clz, x);
                        self.b.bin_k(BinOp::Sub, c, 1)
                    }
                };
                self.write(rd, r);
            }
            Kind::Dp2 { sf, op, rd, rn, rm } => {
                let ty = width(sf);
                let a = self.read(rn, sf);
                let b = self.read(rm, sf);
                let r = match op {
                    Dp2Op::UDiv => self.b.bin(BinOp::UDiv, a, b),
                    Dp2Op::SDiv => self.b.bin(BinOp::SDiv, a, b),
                    _ => {
                        let amt = self.b.bin_k(BinOp::And, b, (ty.bits() - 1) as u128);
                        match op {
                            Dp2Op::Lslv => self.b.shl(a, amt),
                            Dp2Op::Lsrv => self.b.lshr(a, amt),
                            Dp2Op::Asrv => self.b.ashr(a, amt),
                            _ => self.b.fshr(a, a, amt),
                        }
                    }
                };
                self.write(rd, r);
            }
            Kind::Dp3 { sf, op, rd, rn, rm, ra } => {
                let r = match op {
                    Dp3Op::Madd | Dp3Op::Msub => {
                        let a = self.read(rn, sf);
                        let b = self.read(rm, sf);
                        let acc = self.read(ra, sf);
                        let p = self.b.mul(a, b);
                        if op == Dp3Op::Madd { self.b.add(acc, p) } else { self.b.sub(acc, p) }
                    }
                    Dp3Op::Smaddl | Dp3Op::Smsubl | Dp3Op::Umaddl | Dp3Op::Umsubl => {
                        let signed = matches!(op, Dp3Op::Smaddl | Dp3Op::Smsubl);
                        let a = self.read(rn, false);
                        let b = self.read(rm, false);
                        let (a, b) = if signed {
                            (self.b.sext(a, Ty::I64), self.b.sext(b, Ty::I64))
                        } else {
                            (self.b.zext(a, Ty::I64), self.b.zext(b, Ty::I64))
                        };
                        let acc = self.read(ra, true);
                        let p = self.b.mul(a, b);
                        if matches!(op, Dp3Op::Smaddl | Dp3Op::Umaddl) {
                            self.b.add(acc, p)
                        } else {
                            self.b.sub(acc, p)
                        }
                    }
                    Dp3Op::Smulh | Dp3Op::Umulh => {
                        let a = self.read(rn, true);
                        let b = self.read(rm, true);
                        let (a, b) = if op == Dp3Op::Smulh {
                            (self.b.sext(a, Ty::I128), self.b.sext(b, Ty::I128))
                        } else {
                            (self.b.zext(a, Ty::I128), self.b.zext(b, Ty::I128))
                        };
                        let p = self.b.mul(a, b);
                        let hi = self.b.bin_k(BinOp::Lshr, p, 64);
                        self.b.trunc(hi, Ty::I64)
                    }
                };
                self.write(rd, r);
            }

            Kind::Simd(ref s) => self.simd(s),
            Kind::Unknown => {
                self.b.terminate(Term::Trap { pc, why: "instruction not supported by the lifter".into() });
            }
        }
    }

    fn cond_branch(&mut self, c: Val, target: u64, pc: u64) {
        let t = self.block(target);
        let f = self.block(pc + 4);
        self.b.terminate(Term::CondBr(c, t, f));
    }
}
