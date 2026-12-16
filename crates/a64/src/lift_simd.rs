//! Lifting scalar FP and Advanced SIMD to GIR vector and floating-point operations.
//!
//! A V register is a 16-byte `Loc::Q`. Reads take the low bits as the needed type; writes of
//! anything narrower than 128 bits zero the rest, as every A64 SIMD&FP write does (the narrowing
//! "2" forms and the lane inserts are the exceptions and keep the other half / lanes).

use super::Lifter;
use crate::decode::{Addr, Reg};
use crate::simd::*;
use gir::{BinOp, Cast, Elem, FBinOp, FPred, FUnOp, Loc, Pred, RoundMode, Ty, UnOp, VREG, Val};

fn int_elem(bits: u32) -> Elem {
    match bits {
        8 => Elem::I8,
        16 => Elem::I16,
        32 => Elem::I32,
        64 => Elem::I64,
        _ => panic!("no {bits}-bit integer lane"),
    }
}

fn float_elem(bits: u32) -> Elem {
    match bits {
        16 => Elem::F16,
        32 => Elem::F32,
        64 => Elem::F64,
        _ => panic!("no {bits}-bit float lane"),
    }
}

fn ity(sh: Shape) -> Ty {
    Ty::vec(int_elem(sh.ebits()), sh.lanes())
}

fn fty(sh: Shape) -> Ty {
    Ty::vec(float_elem(sh.ebits()), sh.lanes())
}

fn ft(es: u8) -> Ty {
    Ty::float(8 << es)
}

fn rnd(r: Rnd) -> RoundMode {
    match r {
        Rnd::Even => RoundMode::NearestEven,
        Rnd::Away => RoundMode::NearestAway,
        Rnd::Up => RoundMode::Up,
        Rnd::Down => RoundMode::Down,
        Rnd::Zero => RoundMode::Zero,
    }
}

/// `x` repeated in every lane of `ty`.
fn splat_bits(ty: Ty, x: u128) -> u128 {
    let eb = ty.scalar().bits();
    let x = x & ty.scalar().mask();
    (0..ty.lanes()).fold(0, |acc, i| acc | x << (i * eb))
}

/// The value 2^e as a float of type `t` (e within the normal range).
fn pow2(t: Ty, e: i32) -> u128 {
    match t {
        Ty::F32 => ((127 + e) as u128) << 23,
        Ty::F64 => ((1023 + e) as u128) << 52,
        _ => panic!("pow2 of {t}"),
    }
}

impl Lifter<'_> {
    fn kv(&mut self, ty: Ty, x: u128) -> Val {
        self.b.konst(ty, splat_bits(ty, x))
    }

    /// The low `ty.bits()` bits of V register `n`.
    fn vread(&mut self, n: u8, ty: Ty) -> Val {
        let r = self.b.get(Loc::Q(n));
        let bits = ty.bits();
        if bits == 128 {
            return self.b.bitcast(r, ty);
        }
        let v = self.b.bitcast(r, Ty::Vec(int_elem(bits), (128 / bits) as u8));
        let x = self.b.extract(v, 0);
        self.b.bitcast(x, ty)
    }

    /// Write V register `n`; values narrower than 128 bits are zero-extended.
    fn vwrite(&mut self, n: u8, v: Val) {
        let bits = self.b.ty(v).bits();
        let full = if bits == 128 {
            self.b.bitcast(v, VREG)
        } else {
            let e = int_elem(bits);
            let x = self.b.bitcast(v, e.ty());
            let z = self.b.konst(Ty::Vec(e, (128 / bits) as u8), 0);
            let w = self.b.insert(z, x, 0);
            self.b.bitcast(w, VREG)
        };
        self.b.set(Loc::Q(n), full);
    }

    /// Write a 64-bit value to the upper half of V register `n`, keeping the lower half.
    fn vwrite_hi(&mut self, n: u8, v: Val) {
        let d = self.vread(n, Ty::Vec(Elem::I64, 2));
        let x = self.b.bitcast(v, Ty::I64);
        let r = self.b.insert(d, x, 1);
        self.vwrite(n, r);
    }

    /// A narrowing result: the low half (zeroing the rest) or, for the "2" forms, the high half.
    fn write_narrow(&mut self, n: u8, v: Val, hi: bool) {
        if hi { self.vwrite_hi(n, v) } else { self.vwrite(n, v) }
    }

    /// The lower or upper 64 bits of V register `n` as lanes of `e`.
    fn vhalf(&mut self, n: u8, e: Elem, hi: bool) -> Val {
        let d = self.vread(n, Ty::Vec(Elem::I64, 2));
        let x = self.b.extract(d, hi as u32);
        self.b.bitcast(x, Ty::Vec(e, (64 / e.bits()) as u8))
    }

    fn full(&mut self, n: u8, e: Elem) -> Val {
        self.vread(n, Ty::Vec(e, (128 / e.bits()) as u8))
    }

    fn mask_of(&mut self, c: Val, ty: Ty) -> Val {
        self.b.sext(c, ty)
    }

    fn zero(&mut self, ty: Ty) -> Val {
        self.b.konst(ty, 0)
    }

    /// Lanes 0, 2, 4, ... and 1, 3, 5, ... of the concatenation a:b.
    fn evens_odds(&mut self, a: Val, b: Val) -> (Val, Val) {
        let n = self.b.ty(a).lanes() as u8;
        if n == 1 {
            return (a, b);
        }
        let ev = self.b.shuffle(a, b, (0..n).map(|i| 2 * i).collect());
        let od = self.b.shuffle(a, b, (0..n).map(|i| 2 * i + 1).collect());
        (ev, od)
    }

    /// The low or high half of a vector's lanes.
    fn split(&mut self, v: Val) -> (Val, Val) {
        let n = self.b.ty(v).lanes() as u8;
        let lo = self.b.shuffle(v, v, (0..n / 2).collect());
        let hi = self.b.shuffle(v, v, (n / 2..n).collect());
        (lo, hi)
    }

    /// Two vectors with the same lane type side by side.
    fn concat(&mut self, a: Val, b: Val) -> Val {
        let n = self.b.ty(a).lanes() as u8;
        self.b.shuffle(a, b, (0..2 * n).collect())
    }

    /// Reduce lanes pairwise, (0 op 1) op (2 op 3) ..., as Arm's Reduce does.
    fn reduce(&mut self, v: Val, op: &dyn Fn(&mut Self, Val, Val) -> Val) -> Val {
        let mut v = v;
        while self.b.ty(v).lanes() > 2 {
            let (lo, hi) = self.split(v);
            let (ev, od) = self.evens_odds(lo, hi);
            v = op(self, ev, od);
        }
        let a = self.b.extract(v, 0);
        let b = self.b.extract(v, 1);
        op(self, a, b)
    }

    /// Apply `f` to lanes widened to twice their size, a 64-bit half at a time when the widened
    /// vector would not fit in 128 bits; `f` returns lanes of the original size.
    fn widened(&mut self, a: Val, b: Val, signed: bool, f: &dyn Fn(&mut Self, Val, Val) -> Val) -> Val {
        let ty = self.b.ty(a);
        let wt = ty.with_elem(int_elem(2 * ty.scalar().bits()));
        let k = if signed { Cast::Sext } else { Cast::Zext };
        if wt.bits() <= 128 {
            let (wa, wb) = (self.b.cast(k, a, wt), self.b.cast(k, b, wt));
            return f(self, wa, wb);
        }
        let (al, ah) = self.split(a);
        let (bl, bh) = self.split(b);
        let lo = self.widened(al, bl, signed, f);
        let hi = self.widened(ah, bh, signed, f);
        self.concat(lo, hi)
    }

    /// Clamp a signed value to the range of a signed (or, `to_unsigned`, unsigned) `bits`-bit
    /// integer.
    fn clamp_s(&mut self, v: Val, bits: u32, to_unsigned: bool) -> Val {
        let ty = self.b.ty(v);
        let (lo, hi) = if to_unsigned {
            (0u128, (1u128 << bits) - 1)
        } else {
            ((1u128 << (bits - 1)).wrapping_neg(), (1u128 << (bits - 1)) - 1)
        };
        let (lo, hi) = (self.kv(ty, lo), self.kv(ty, hi));
        let v = self.b.bin(BinOp::Smax, v, lo);
        self.b.bin(BinOp::Smin, v, hi)
    }

    fn clamp_u(&mut self, v: Val, bits: u32) -> Val {
        let ty = self.b.ty(v);
        let hi = self.kv(ty, (1u128 << bits) - 1);
        self.b.bin(BinOp::Umin, v, hi)
    }

    /// Shift right by an immediate 1..=width, rounding to nearest if `round`.
    fn shr_imm(&mut self, a: Val, s: u32, signed: bool, round: bool) -> Val {
        let ty = self.b.ty(a);
        let eb = ty.scalar().bits();
        let op = if signed { BinOp::Ashr } else { BinOp::Lshr };
        let main = if s >= eb {
            if signed {
                let k = self.kv(ty, (eb - 1) as u128);
                self.b.bin(BinOp::Ashr, a, k)
            } else {
                self.zero(ty)
            }
        } else {
            let k = self.kv(ty, s as u128);
            self.b.bin(op, a, k)
        };
        if !round {
            return main;
        }
        let k = self.kv(ty, (s - 1) as u128);
        let r = self.b.bin(BinOp::Lshr, a, k);
        let one = self.kv(ty, 1);
        let r = self.b.and(r, one);
        self.b.add(main, r)
    }

    /// SSHL / USHL / SRSHL / URSHL: shift by the signed low byte of each lane of `b`.
    /// The shift of the register forms: the low byte of each lane, signed.
    fn shift_amount(&mut self, b: Val) -> Val {
        let ty = self.b.ty(b);
        let eb = ty.scalar().bits();
        if eb > 8 {
            let k = self.kv(ty, (eb - 8) as u128);
            let t = self.b.shl(b, k);
            self.b.ashr(t, k)
        } else {
            b
        }
    }

    /// SQSHL / UQSHL / SQRSHL / UQRSHL (register): saturating to the left, as SSHL / USHL /
    /// SRSHL / URSHL to the right (which cannot overflow).
    fn qshift_reg(&mut self, a: Val, b: Val, signed: bool, round: bool) -> Val {
        let ty = self.b.ty(a);
        let eb = ty.scalar().bits();
        let right = self.shift_reg(a, b, signed, round);
        let s = self.shift_amount(b);
        let z = self.zero(ty);
        let maxk = self.kv(ty, (eb - 1) as u128);
        let ebk = self.kv(ty, eb as u128);
        let sl = self.b.and(s, maxk);
        let shifted = self.b.shl(a, sl);
        let back = if signed { self.b.ashr(shifted, sl) } else { self.b.lshr(shifted, sl) };
        let lost = self.b.cmp(Pred::Ne, back, a);
        let big = self.b.cmp(Pred::Sge, s, ebk);
        let nz = self.b.cmp(Pred::Ne, a, z);
        let gone = self.b.and(big, nz);
        let ovf = self.b.or(lost, gone);
        let m = ty.scalar().mask();
        let sat = if signed {
            let (maxv, minv) = (self.kv(ty, m >> 1), self.kv(ty, !(m >> 1) & m));
            let neg = self.b.cmp(Pred::Slt, a, z);
            self.b.select(neg, minv, maxv)
        } else {
            self.kv(ty, m)
        };
        let left = self.b.select(ovf, sat, shifted);
        let neg = self.b.cmp(Pred::Slt, s, z);
        self.b.select(neg, right, left)
    }

    fn shift_reg(&mut self, a: Val, b: Val, signed: bool, round: bool) -> Val {
        let ty = self.b.ty(a);
        let eb = ty.scalar().bits();
        let s = self.shift_amount(b);
        let z = self.zero(ty);
        let ebk = self.kv(ty, eb as u128);
        let maxk = self.kv(ty, (eb - 1) as u128);
        // Left: s in 0..eb, 0 beyond.
        let big = self.b.cmp(Pred::Sge, s, ebk);
        let sl = self.b.and(s, maxk);
        let l = self.b.shl(a, sl);
        let left = self.b.select(big, z, l);
        // Right by r = -s, compared unsigned: for byte lanes s = -128 gives r = 0x80, and for s >= 0
        // r is huge but the left result is the one selected.
        let r = self.b.sub(z, s);
        let rc = self.b.bin(BinOp::Umin, r, maxk);
        let rbig = self.b.cmp(Pred::Uge, r, ebk);
        let right = if signed {
            self.b.ashr(a, rc)
        } else {
            let sh = self.b.lshr(a, rc);
            self.b.select(rbig, z, sh)
        };
        let right = if round {
            // + the last bit shifted out, which is bit r-1; nothing once r exceeds the width.
            let one = self.kv(ty, 1);
            let rm1 = self.b.sub(r, one);
            let rm1c = self.b.bin(BinOp::Umin, rm1, maxk);
            let bitv = self.b.lshr(a, rm1c);
            let bitv = self.b.and(bitv, one);
            let rge = self.b.cmp(Pred::Ugt, r, ebk);
            let bitv = self.b.select(rge, z, bitv);
            let sum = self.b.add(right, bitv);
            // Signed and r >= width: the rounded result is 0.
            if signed { self.b.select(rbig, z, sum) } else { sum }
        } else {
            right
        };
        let neg = self.b.cmp(Pred::Slt, s, z);
        self.b.select(neg, right, left)
    }

    fn abd(&mut self, a: Val, b: Val, signed: bool) -> Val {
        let gt = self.b.cmp(if signed { Pred::Sgt } else { Pred::Ugt }, a, b);
        let d1 = self.b.sub(a, b);
        let d2 = self.b.sub(b, a);
        self.b.select(gt, d1, d2)
    }

    fn fconst(&mut self, ty: Ty, v: f64) -> Val {
        let bits = match ty.scalar() {
            Ty::F32 => (v as f32).to_bits() as u128,
            Ty::F64 => v.to_bits() as u128,
            t => panic!("constant of {t}"),
        };
        self.kv(ty, bits)
    }

    /// a * b where 0 * inf gives `special` (2.0 for FMULX with the product's sign, or the
    /// FRECPS / FRSQRTS constants), else `f(a, b)`.
    fn zero_times_inf(&mut self, a: Val, b: Val) -> Val {
        let ty = self.b.ty(a);
        let z = self.fconst(ty, 0.0);
        let inf = self.fconst(ty, f64::INFINITY);
        let (aa, ab) = (self.b.fun(FUnOp::Abs, a), self.b.fun(FUnOp::Abs, b));
        let az = self.b.fcmp(FPred::Eq, aa, z);
        let bz = self.b.fcmp(FPred::Eq, ab, z);
        let ai = self.b.fcmp(FPred::Eq, aa, inf);
        let bi = self.b.fcmp(FPred::Eq, ab, inf);
        let c1 = self.b.and(az, bi);
        let c2 = self.b.and(ai, bz);
        self.b.or(c1, c2)
    }

    fn fmulx(&mut self, a: Val, b: Val) -> Val {
        let ty = self.b.ty(a);
        let p = self.b.fbin(FBinOp::Mul, a, b);
        let special = self.zero_times_inf(a, b);
        let it = ty.with_elem(int_elem(ty.scalar().bits()));
        let (ia, ib) = (self.b.bitcast(a, it), self.b.bitcast(b, it));
        let sign = self.b.xor(ia, ib);
        let sm = self.kv(it, 1u128 << (ty.scalar().bits() - 1));
        let sign = self.b.and(sign, sm);
        let two = self.fconst(ty, 2.0);
        let two = self.b.bitcast(two, it);
        let two = self.b.or(two, sign);
        let two = self.b.bitcast(two, ty);
        self.b.select(special, two, p)
    }

    /// FRECPS (2 - a*b) and FRSQRTS ((3 - a*b) / 2), fused.
    fn step(&mut self, a: Val, b: Val, rsqrt: bool) -> Val {
        let ty = self.b.ty(a);
        let na = self.b.fun(FUnOp::Neg, a);
        let c = self.fconst(ty, if rsqrt { 3.0 } else { 2.0 });
        let r = self.b.fma(na, b, c);
        let r = if rsqrt {
            let h = self.fconst(ty, 0.5);
            self.b.fbin(FBinOp::Mul, r, h)
        } else {
            r
        };
        let special = self.zero_times_inf(a, b);
        let k = self.fconst(ty, if rsqrt { 1.5 } else { 2.0 });
        self.b.select(special, k, r)
    }

    fn fcmp_mask(&mut self, p: FPred, a: Val, b: Val) -> Val {
        let ty = self.b.ty(a);
        let c = self.b.fcmp(p, a, b);
        self.mask_of(c, ty.with_elem(int_elem(ty.scalar().bits())))
    }

    fn icmp_mask(&mut self, p: Pred, a: Val, b: Val) -> Val {
        let ty = self.b.ty(a);
        let c = self.b.cmp(p, a, b);
        self.mask_of(c, ty)
    }

    /// Float to integer lanes of the same width, rounding as given; saturating.
    fn f2i(&mut self, x: Val, r: Rnd, signed: bool) -> Val {
        let ty = self.b.ty(x);
        let x = if r == Rnd::Zero { x } else { self.b.fun(FUnOp::Round(rnd(r)), x) };
        let it = ty.with_elem(int_elem(ty.scalar().bits()));
        self.b.cast(if signed { Cast::FpToSiSat } else { Cast::FpToUiSat }, x, it)
    }

    fn i2f(&mut self, x: Val, signed: bool, to: Ty) -> Val {
        self.b.cast(if signed { Cast::SiToFp } else { Cast::UiToFp }, x, to)
    }

    pub(super) fn simd(&mut self, k: &Simd) {
        match *k {
            Simd::Load { rt, size, addr } => {
                let (a, wb) = self.address(&addr);
                let ty = if size == 16 { VREG } else { Ty::from_bytes(size) };
                let v = self.b.load(ty, a);
                self.vwrite(rt, v);
                self.writeback(wb);
            }
            Simd::Store { rt, size, addr } => {
                let (a, wb) = self.address(&addr);
                let ty = if size == 16 { VREG } else { Ty::from_bytes(size) };
                let v = self.vread(rt, ty);
                self.b.store(a, v);
                self.writeback(wb);
            }
            Simd::Pair { load, size, rt, rt2, base, off, mode } => {
                let (a, wb) = self.address(&Addr::Imm { base, off, mode });
                let a2 = self.b.bin_k(BinOp::Add, a, size as u128);
                let ty = if size == 16 { VREG } else { Ty::from_bytes(size) };
                if load {
                    let v1 = self.b.load(ty, a);
                    let v2 = self.b.load(ty, a2);
                    self.vwrite(rt, v1);
                    self.vwrite(rt2, v2);
                } else {
                    let v1 = self.vread(rt, ty);
                    let v2 = self.vread(rt2, ty);
                    self.b.store(a, v1);
                    self.b.store(a2, v2);
                }
                self.writeback(wb);
            }
            Simd::Multi { load, q, es, selem, regs, rt, rn, post } => {
                let base = self.read(rn, true);
                let sh = Shape::vec(q, es as u32);
                let (ty, n, eb) = (ity(sh), sh.lanes(), 1u32 << es);
                let rbytes = if q { 16 } else { 8 };
                if selem == 1 {
                    for r in 0..regs {
                        let a = self.b.bin_k(BinOp::Add, base, (r as u32 * rbytes) as u128);
                        let reg = (rt + r) % 32;
                        if load {
                            let v = self.b.load(ty, a);
                            self.vwrite(reg, v);
                        } else {
                            let v = self.vread(reg, ty);
                            self.b.store(a, v);
                        }
                    }
                } else {
                    let mut vals: Vec<Val> = Vec::new();
                    for r in 0..selem {
                        let reg = (rt + r) % 32;
                        vals.push(if load { self.zero(ty) } else { self.vread(reg, ty) });
                    }
                    for e in 0..n {
                        for r in 0..selem as u32 {
                            let a = self.b.bin_k(BinOp::Add, base, ((e * selem as u32 + r) * eb) as u128);
                            if load {
                                let x = self.b.load(ty.scalar(), a);
                                vals[r as usize] = self.b.insert(vals[r as usize], x, e);
                            } else {
                                let x = self.b.extract(vals[r as usize], e);
                                self.b.store(a, x);
                            }
                        }
                    }
                    if load {
                        for r in 0..selem {
                            let reg = (rt + r) % 32;
                            self.vwrite(reg, vals[r as usize]);
                        }
                    }
                }
                self.post(rn, base, post, regs as u32 * rbytes);
            }
            Simd::Single { load, q, es, selem, idx, replicate, rt, rn, post } => {
                let base = self.read(rn, true);
                let e = int_elem(8 << es);
                let eb = 1u32 << es;
                for r in 0..selem as u32 {
                    let a = self.b.bin_k(BinOp::Add, base, (r * eb) as u128);
                    let reg = (rt + r as u8) % 32;
                    if replicate {
                        let x = self.b.load(e.ty(), a);
                        let lanes = (if q { 16 } else { 8 }) >> es;
                        let v = if lanes == 1 { x } else { self.b.splat(x, lanes) };
                        self.vwrite(reg, v);
                    } else if load {
                        let x = self.b.load(e.ty(), a);
                        let d = self.full(reg, e);
                        let v = self.b.insert(d, x, idx as u32);
                        self.vwrite(reg, v);
                    } else {
                        let d = self.full(reg, e);
                        let x = self.b.extract(d, idx as u32);
                        self.b.store(a, x);
                    }
                }
                self.post(rn, base, post, selem as u32 * eb);
            }

            Simd::FImm { es, rd, bits } => {
                let v = self.b.konst(ft(es), bits as u128);
                self.vwrite(rd, v);
            }
            Simd::F1 { es, op, rd, rn } => {
                let x = self.vread(rn, ft(es));
                let r = match op {
                    F1::Mov => x,
                    F1::Abs => self.b.fun(FUnOp::Abs, x),
                    F1::Neg => self.b.fun(FUnOp::Neg, x),
                    F1::Sqrt => self.b.fun(FUnOp::Sqrt, x),
                    F1::Rint(r) => self.b.fun(FUnOp::Round(rnd(r)), x),
                    F1::Cvt(to) => {
                        let k = if to > es { Cast::FpExt } else { Cast::FpTrunc };
                        self.b.cast(k, x, ft(to))
                    }
                };
                self.vwrite(rd, r);
            }
            Simd::F2 { es, op, rd, rn, rm } => {
                let (a, b) = (self.vread(rn, ft(es)), self.vread(rm, ft(es)));
                let r = match op {
                    F2::Mul => self.b.fbin(FBinOp::Mul, a, b),
                    F2::Div => self.b.fbin(FBinOp::Div, a, b),
                    F2::Add => self.b.fbin(FBinOp::Add, a, b),
                    F2::Sub => self.b.fbin(FBinOp::Sub, a, b),
                    F2::Max => self.b.fbin(FBinOp::Max, a, b),
                    F2::Min => self.b.fbin(FBinOp::Min, a, b),
                    F2::MaxNm => self.b.fbin(FBinOp::MaxNum, a, b),
                    F2::MinNm => self.b.fbin(FBinOp::MinNum, a, b),
                    F2::NMul => {
                        let p = self.b.fbin(FBinOp::Mul, a, b);
                        self.b.fun(FUnOp::Neg, p)
                    }
                };
                self.vwrite(rd, r);
            }
            Simd::F3 { es, neg_prod, neg_acc, rd, rn, rm, ra } => {
                let t = ft(es);
                let (n, m, a) = (self.vread(rn, t), self.vread(rm, t), self.vread(ra, t));
                let n = if neg_prod { self.b.fun(FUnOp::Neg, n) } else { n };
                let a = if neg_acc { self.b.fun(FUnOp::Neg, a) } else { a };
                let r = self.b.fma(n, m, a);
                self.vwrite(rd, r);
            }
            Simd::FCmp { es, rn, rm } => {
                let t = ft(es);
                let a = self.vread(rn, t);
                let b = match rm {
                    Some(m) => self.vread(m, t),
                    None => self.b.konst(t, 0),
                };
                let f = self.fp_flags(a, b);
                self.set_flags(f);
            }
            Simd::FCcmp { es, rn, rm, nzcv, cond } => {
                let c = self.cond(cond);
                let t = ft(es);
                let (a, b) = (self.vread(rn, t), self.vread(rm, t));
                let f = self.fp_flags(a, b);
                for (i, l) in [Loc::N, Loc::Z, Loc::C, Loc::V].into_iter().enumerate() {
                    let fallback = self.k(Ty::I1, ((nzcv >> (3 - i)) & 1) as u128);
                    let v = self.b.select(c, f[i], fallback);
                    self.b.set(l, v);
                }
            }
            Simd::FCsel { es, rd, rn, rm, cond } => {
                let c = self.cond(cond);
                let t = ft(es);
                let (a, b) = (self.vread(rn, t), self.vread(rm, t));
                let r = self.b.select(c, a, b);
                self.vwrite(rd, r);
            }
            Simd::IntToFp { sf, es, signed, fbits, rd, rn } => {
                let x = self.read(rn, sf);
                let t = ft(es);
                let f = self.i2f(x, signed, t);
                let f = if fbits > 0 {
                    let k = self.b.konst(t, pow2(t, -(fbits as i32)));
                    self.b.fbin(FBinOp::Mul, f, k)
                } else {
                    f
                };
                self.vwrite(rd, f);
            }
            Simd::FpToInt { sf, es, signed, rnd: r, fbits, rd, rn } => {
                let t = ft(es);
                let x = self.vread(rn, t);
                let x = if fbits > 0 {
                    let k = self.b.konst(t, pow2(t, fbits as i32));
                    self.b.fbin(FBinOp::Mul, x, k)
                } else {
                    x
                };
                let x = if r == Rnd::Zero { x } else { self.b.fun(FUnOp::Round(rnd(r)), x) };
                let it = if sf { Ty::I64 } else { Ty::I32 };
                let v = self.b.cast(if signed { Cast::FpToSiSat } else { Cast::FpToUiSat }, x, it);
                self.write(rd, v);
            }
            Simd::FMovGp { to_gp, sf, top, gp, v } => {
                if to_gp {
                    let x = if top {
                        let d = self.full(v, Elem::I64);
                        self.b.extract(d, 1)
                    } else {
                        self.vread(v, if sf { Ty::I64 } else { Ty::I32 })
                    };
                    self.write(gp, x);
                } else {
                    let x = self.read(gp, sf);
                    if top {
                        self.vwrite_hi(v, x);
                    } else {
                        self.vwrite(v, x);
                    }
                }
            }

            Simd::V3 { sh, op, rd, rn, rm } => self.v3(sh, op, rd, rn, rm),
            Simd::V2 { sh, op, rd, rn } => self.v2(sh, op, rd, rn),
            Simd::Crypto { id, rd, rn, rm } => {
                use crate::helpers::*;
                let q = |l: &mut Self, r: u8| l.vread(r, Ty::I128);
                let args = match id {
                    AESMC | AESIMC | SHA1H => vec![q(self, rn)],
                    AESE | AESD | SHA1SU1 | SHA256SU0 => vec![q(self, rd), q(self, rn)],
                    _ => vec![q(self, rd), q(self, rn), q(self, rm)],
                };
                let r = self.b.helper(id, &args, Ty::I128);
                self.vwrite(rd, r);
            }
            Simd::VD { q, es, op: VD::Pmull, rd, rn, rm } => {
                let d = Ty::Vec(Elem::I64, 2);
                let (a, b) = (self.vread(rn, d), self.vread(rm, d));
                let (a, b) = (self.b.extract(a, q as u32), self.b.extract(b, q as u32));
                let id = if es == 3 { crate::helpers::PMULL64 } else { crate::helpers::PMULL8 };
                let r = self.b.helper(id, &[a, b], Ty::I128);
                self.vwrite(rd, r);
            }
            Simd::VD { q, es, op, rd, rn, rm } => {
                let e = int_elem(8 << es);
                let b = self.vhalf(rm, e, q);
                self.vd(q, es, op, rd, rn, rm, b);
            }
            Simd::Across { q, es, op, rd, rn } => self.across(q, es, op, rd, rn),
            Simd::Shift { sh, op, shift, rd, rn } => self.shift(sh, op, shift as u32, rd, rn),
            Simd::Index { sh, op, rd, rn, rm, idx } => self.index(sh, op, rd, rn, rm, idx),
            Simd::DupElem { sh, rd, rn, idx } => {
                let e = int_elem(sh.ebits());
                let src = self.full(rn, e);
                let x = self.b.extract(src, idx as u32);
                let v = if sh.lanes() == 1 { x } else { self.b.splat(x, sh.lanes()) };
                self.vwrite(rd, v);
            }
            Simd::DupGp { q, es, rd, rn } => {
                let sh = Shape::vec(q, es as u32);
                let x = self.read(rn, true);
                let x = self.b.trunc(x, int_elem(sh.ebits()).ty());
                let v = if sh.lanes() == 1 { x } else { self.b.splat(x, sh.lanes()) };
                self.vwrite(rd, v);
            }
            Simd::InsElem { es, rd, idx, rn, idx2 } => {
                let e = int_elem(8 << es);
                let src = self.full(rn, e);
                let x = self.b.extract(src, idx2 as u32);
                let d = self.full(rd, e);
                let v = self.b.insert(d, x, idx as u32);
                self.vwrite(rd, v);
            }
            Simd::InsGp { es, rd, idx, rn } => {
                let e = int_elem(8 << es);
                let x = self.read(rn, true);
                let x = self.b.trunc(x, e.ty());
                let d = self.full(rd, e);
                let v = self.b.insert(d, x, idx as u32);
                self.vwrite(rd, v);
            }
            Simd::Mov { es, signed, to64, rd, rn, idx } => {
                let e = int_elem(8 << es);
                let src = self.full(rn, e);
                let x = self.b.extract(src, idx as u32);
                let t = if to64 { Ty::I64 } else { Ty::I32 };
                let v = if signed { self.b.sext(x, t) } else { self.b.zext(x, t) };
                self.write(rd, v);
            }
            Simd::Perm { q, es, op, rd, rn, rm } => {
                let ty = ity(Shape::vec(q, es as u32));
                let n = ty.lanes() as u8;
                let (a, b) = (self.vread(rn, ty), self.vread(rm, ty));
                let idx: Vec<u8> = (0..n)
                    .map(|i| match op {
                        Perm::Uzp1 => 2 * i,
                        Perm::Uzp2 => 2 * i + 1,
                        Perm::Trn1 => {
                            if i % 2 == 0 {
                                i
                            } else {
                                n + i - 1
                            }
                        }
                        Perm::Trn2 => {
                            if i % 2 == 0 {
                                i + 1
                            } else {
                                n + i
                            }
                        }
                        Perm::Zip1 => {
                            if i % 2 == 0 {
                                i / 2
                            } else {
                                n + i / 2
                            }
                        }
                        Perm::Zip2 => {
                            if i % 2 == 0 {
                                n / 2 + i / 2
                            } else {
                                n + n / 2 + i / 2
                            }
                        }
                    })
                    .collect();
                let r = self.b.shuffle(a, b, idx);
                self.vwrite(rd, r);
            }
            Simd::Ext { q, rd, rn, rm, idx } => {
                let ty = Ty::Vec(Elem::I8, if q { 16 } else { 8 });
                let n = ty.lanes() as u8;
                let (a, b) = (self.vread(rn, ty), self.vread(rm, ty));
                let r = self.b.shuffle(a, b, (idx..idx + n).collect());
                self.vwrite(rd, r);
            }
            Simd::Tbl { q, tbx, len, rd, rn, rm } => {
                let ty = Ty::Vec(Elem::I8, if q { 16 } else { 8 });
                let n = ty.lanes();
                let ix = self.vread(rm, ty);
                let mut acc = if tbx { self.vread(rd, ty) } else { self.zero(ty) };
                for j in 0..len {
                    let t = self.full((rn + j) % 32, Elem::I8);
                    for k in 0..16u32 {
                        let kk = self.kv(ty, (16 * j as u32 + k) as u128);
                        let m = self.b.cmp(Pred::Eq, ix, kk);
                        let x = self.b.extract(t, k);
                        let x = self.b.splat(x, n);
                        acc = self.b.select(m, x, acc);
                    }
                }
                self.vwrite(rd, acc);
            }
            Simd::VImm { q, es, op, imm, rd } => {
                let lanes = (if q { 16 } else { 8 }) >> es;
                let ty = Ty::vec(int_elem(8 << es), lanes);
                let c = self.kv(ty, imm as u128);
                let r = match op {
                    0 => c,
                    1 => {
                        let d = self.vread(rd, ty);
                        self.b.or(d, c)
                    }
                    _ => {
                        let d = self.vread(rd, ty);
                        let nc = self.b.not(c);
                        self.b.and(d, nc)
                    }
                };
                self.vwrite(rd, r);
            }
        }
    }

    fn writeback(&mut self, wb: Option<(Reg, Val)>) {
        if let Some((base, nv)) = wb {
            self.write(base, nv);
        }
    }

    fn post(&mut self, rn: Reg, base: Val, post: Post, bytes: u32) {
        let nv = match post {
            Post::None => return,
            Post::Imm => self.b.bin_k(BinOp::Add, base, bytes as u128),
            Post::Reg(rm) => {
                let m = self.read(rm, true);
                self.b.add(base, m)
            }
        };
        self.write(rn, nv);
    }

    /// NZCV of an FP compare: less 1000, equal 0110, greater 0010, unordered 0011.
    fn fp_flags(&mut self, a: Val, b: Val) -> [Val; 4] {
        let lt = self.b.fcmp(FPred::Lt, a, b);
        let eq = self.b.fcmp(FPred::Eq, a, b);
        let c = self.b.not(lt);
        let v = self.b.fcmp(FPred::Uno, a, b);
        [lt, eq, c, v]
    }

    fn v3(&mut self, sh: Shape, op: V3, rd: u8, rn: u8, rm: u8) {
        let fp = matches!(
            op,
            V3::Fadd
                | V3::Fsub
                | V3::Fmul
                | V3::Fdiv
                | V3::Fmax
                | V3::Fmin
                | V3::Fmaxnm
                | V3::Fminnm
                | V3::Fmla
                | V3::Fmls
                | V3::Fabd
                | V3::Fcmeq
                | V3::Fcmge
                | V3::Fcmgt
                | V3::Facge
                | V3::Facgt
                | V3::Faddp
                | V3::Fmaxp
                | V3::Fminp
                | V3::Fmaxnmp
                | V3::Fminnmp
                | V3::Fmulx
                | V3::Frecps
                | V3::Frsqrts
        );
        let ty = if fp { fty(sh) } else { ity(sh) };
        let (a, b) = (self.vread(rn, ty), self.vread(rm, ty));
        let r = match op {
            V3::Add => self.b.add(a, b),
            V3::Sub => self.b.sub(a, b),
            V3::Mul => self.b.mul(a, b),
            V3::Pmul => {
                let it = Ty::from_bits(ty.bits());
                let (x, y) = (self.b.bitcast(a, it), self.b.bitcast(b, it));
                let r = self.b.helper(crate::helpers::PMUL8, &[x, y], it);
                self.b.bitcast(r, ty)
            }
            V3::Mla | V3::Mls => {
                let d = self.vread(rd, ty);
                let p = self.b.mul(a, b);
                if op == V3::Mla { self.b.add(d, p) } else { self.b.sub(d, p) }
            }
            V3::And => self.b.and(a, b),
            V3::Orr => self.b.or(a, b),
            V3::Eor => self.b.xor(a, b),
            V3::Bic => {
                let nb = self.b.not(b);
                self.b.and(a, nb)
            }
            V3::Orn => {
                let nb = self.b.not(b);
                self.b.or(a, nb)
            }
            V3::Bsl | V3::Bit | V3::Bif => {
                let d = self.vread(rd, ty);
                // Take a's bits where the mask is set, keep the other operand's elsewhere.
                let (keep, mask) = match op {
                    V3::Bsl => (b, d),
                    V3::Bit => (d, b),
                    _ => (d, self.b.not(b)),
                };
                let x = self.b.xor(keep, a);
                let x = self.b.and(x, mask);
                self.b.xor(keep, x)
            }
            V3::Smax => self.b.bin(BinOp::Smax, a, b),
            V3::Smin => self.b.bin(BinOp::Smin, a, b),
            V3::Umax => self.b.bin(BinOp::Umax, a, b),
            V3::Umin => self.b.bin(BinOp::Umin, a, b),
            V3::Sabd | V3::Uabd => self.abd(a, b, op == V3::Sabd),
            V3::Saba | V3::Uaba => {
                let d = self.vread(rd, ty);
                let x = self.abd(a, b, op == V3::Saba);
                self.b.add(d, x)
            }
            V3::Shadd | V3::Uhadd | V3::Srhadd | V3::Urhadd | V3::Shsub | V3::Uhsub => {
                let signed = matches!(op, V3::Shadd | V3::Srhadd | V3::Shsub);
                let one = self.kv(ty, 1);
                let sop = if signed { BinOp::Ashr } else { BinOp::Lshr };
                let (ha, hb) = (self.b.bin(sop, a, one), self.b.bin(sop, b, one));
                let low = match op {
                    V3::Shadd | V3::Uhadd => self.b.and(a, b),
                    V3::Srhadd | V3::Urhadd => self.b.or(a, b),
                    _ => {
                        let na = self.b.not(a);
                        self.b.and(na, b)
                    }
                };
                let low = self.b.and(low, one);
                if matches!(op, V3::Shsub | V3::Uhsub) {
                    let d = self.b.sub(ha, hb);
                    self.b.sub(d, low)
                } else {
                    let s = self.b.add(ha, hb);
                    self.b.add(s, low)
                }
            }
            V3::Sqadd => self.b.bin(BinOp::SaddSat, a, b),
            V3::Uqadd => self.b.bin(BinOp::UaddSat, a, b),
            V3::Sqsub => self.b.bin(BinOp::SsubSat, a, b),
            V3::Uqsub => self.b.bin(BinOp::UsubSat, a, b),
            V3::Cmeq => self.icmp_mask(Pred::Eq, a, b),
            V3::Cmgt => self.icmp_mask(Pred::Sgt, a, b),
            V3::Cmge => self.icmp_mask(Pred::Sge, a, b),
            V3::Cmhi => self.icmp_mask(Pred::Ugt, a, b),
            V3::Cmhs => self.icmp_mask(Pred::Uge, a, b),
            V3::Cmtst => {
                let x = self.b.and(a, b);
                let z = self.zero(ty);
                self.icmp_mask(Pred::Ne, x, z)
            }
            V3::Sshl => self.shift_reg(a, b, true, false),
            V3::Ushl => self.shift_reg(a, b, false, false),
            V3::Srshl => self.shift_reg(a, b, true, true),
            V3::Urshl => self.shift_reg(a, b, false, true),
            V3::Sqshl => self.qshift_reg(a, b, true, false),
            V3::Uqshl => self.qshift_reg(a, b, false, false),
            V3::Sqrshl => self.qshift_reg(a, b, true, true),
            V3::Uqrshl => self.qshift_reg(a, b, false, true),
            V3::Addp | V3::Smaxp | V3::Sminp | V3::Umaxp | V3::Uminp => {
                let (ev, od) = self.evens_odds(a, b);
                match op {
                    V3::Addp => self.b.add(ev, od),
                    V3::Smaxp => self.b.bin(BinOp::Smax, ev, od),
                    V3::Sminp => self.b.bin(BinOp::Smin, ev, od),
                    V3::Umaxp => self.b.bin(BinOp::Umax, ev, od),
                    _ => self.b.bin(BinOp::Umin, ev, od),
                }
            }
            V3::Sqdmulh | V3::Sqrdmulh => self.sqdmulh(a, b, op == V3::Sqrdmulh),
            V3::Fadd => self.b.fbin(FBinOp::Add, a, b),
            V3::Fsub => self.b.fbin(FBinOp::Sub, a, b),
            V3::Fmul => self.b.fbin(FBinOp::Mul, a, b),
            V3::Fdiv => self.b.fbin(FBinOp::Div, a, b),
            V3::Fmax => self.b.fbin(FBinOp::Max, a, b),
            V3::Fmin => self.b.fbin(FBinOp::Min, a, b),
            V3::Fmaxnm => self.b.fbin(FBinOp::MaxNum, a, b),
            V3::Fminnm => self.b.fbin(FBinOp::MinNum, a, b),
            V3::Fmla | V3::Fmls => {
                let d = self.vread(rd, ty);
                let a = if op == V3::Fmls { self.b.fun(FUnOp::Neg, a) } else { a };
                self.b.fma(a, b, d)
            }
            V3::Fabd => {
                let d = self.b.fbin(FBinOp::Sub, a, b);
                self.b.fun(FUnOp::Abs, d)
            }
            V3::Fcmeq => self.fcmp_mask(FPred::Eq, a, b),
            V3::Fcmge => self.fcmp_mask(FPred::Ge, a, b),
            V3::Fcmgt => self.fcmp_mask(FPred::Gt, a, b),
            V3::Facge | V3::Facgt => {
                let (x, y) = (self.b.fun(FUnOp::Abs, a), self.b.fun(FUnOp::Abs, b));
                self.fcmp_mask(if op == V3::Facge { FPred::Ge } else { FPred::Gt }, x, y)
            }
            V3::Faddp | V3::Fmaxp | V3::Fminp | V3::Fmaxnmp | V3::Fminnmp => {
                let (ev, od) = self.evens_odds(a, b);
                let f = match op {
                    V3::Faddp => FBinOp::Add,
                    V3::Fmaxp => FBinOp::Max,
                    V3::Fminp => FBinOp::Min,
                    V3::Fmaxnmp => FBinOp::MaxNum,
                    _ => FBinOp::MinNum,
                };
                self.b.fbin(f, ev, od)
            }
            V3::Fmulx => self.fmulx(a, b),
            V3::Frecps => self.step(a, b, false),
            V3::Frsqrts => self.step(a, b, true),
        };
        self.vwrite(rd, r);
    }

    /// SQDMULH / SQRDMULH: the high half of 2ab (+ rounding), saturated.
    fn sqdmulh(&mut self, a: Val, b: Val, round: bool) -> Val {
        let eb = self.b.ty(a).scalar().bits();
        self.widened(a, b, true, &|l: &mut Self, wa, wb| {
            let wt = l.b.ty(wa);
            let p = l.b.mul(wa, wb);
            let p = if round {
                let r = l.kv(wt, 1u128 << (eb - 2));
                l.b.add(p, r)
            } else {
                p
            };
            let k = l.kv(wt, (eb - 1) as u128);
            let s = l.b.ashr(p, k);
            let s = l.clamp_s(s, eb, false);
            l.b.trunc(s, wt.with_elem(int_elem(eb)))
        })
    }

    /// SQRDMLAH (`sub` false) and SQRDMLSH (`sub` true): `acc +/- high(2*a*b)` with rounding, saturated.
    /// The sum is `acc + floor((2ab + 2^(eb-1)) / 2^eb)` (or with `2ab` negated), which is computed
    /// exactly in the doubled width and saturated once at the end.
    fn sqrdmlh_acc(&mut self, acc: Val, a: Val, b: Val, sub: bool) -> Val {
        let ty = self.b.ty(a);
        let eb = ty.scalar().bits();
        let wt = ty.with_elem(int_elem(2 * eb));
        if wt.bits() > 128 {
            let (al, ah) = self.split(a);
            let (bl, bh) = self.split(b);
            let (cl, ch) = self.split(acc);
            let lo = self.sqrdmlh_acc(cl, al, bl, sub);
            let hi = self.sqrdmlh_acc(ch, ah, bh, sub);
            return self.concat(lo, hi);
        }
        let wa = self.b.cast(Cast::Sext, a, wt);
        let wb = self.b.cast(Cast::Sext, b, wt);
        let wc = self.b.cast(Cast::Sext, acc, wt);
        let p = self.b.mul(wa, wb);
        let r = self.kv(wt, 1u128 << (eb - 2));
        // floor((2ab + 2^(eb-1)) / 2^eb) is floor((ab + 2^(eb-2)) / 2^(eb-1)); the subtract form
        // uses (2^(eb-2) - ab) for the same reason.
        let t = if sub { self.b.sub(r, p) } else { self.b.add(p, r) };
        let k = self.kv(wt, (eb - 1) as u128);
        let t = self.b.ashr(t, k);
        let s = self.b.add(wc, t);
        let s = self.clamp_s(s, eb, false);
        self.b.trunc(s, ty.with_elem(int_elem(eb)))
    }

    fn v2(&mut self, sh: Shape, op: V2, rd: u8, rn: u8) {
        let eb = sh.ebits();
        let it = ity(sh);
        let r = match op {
            V2::Rev64 | V2::Rev32 | V2::Rev16 => {
                let group = match op {
                    V2::Rev64 => 64,
                    V2::Rev32 => 32,
                    _ => 16,
                } / eb;
                let a = self.vread(rn, it);
                let n = it.lanes();
                let idx = (0..n).map(|i| ((i / group) * group + (group - 1 - i % group)) as u8).collect();
                self.b.shuffle(a, a, idx)
            }
            V2::Saddlp | V2::Uaddlp | V2::Sadalp | V2::Uadalp => {
                let signed = matches!(op, V2::Saddlp | V2::Sadalp);
                let a = self.vread(rn, it);
                let n = it.lanes() as u8;
                // Two lanes pair into a single (scalar) double-width lane.
                let (ev, od, wt) = if n == 2 {
                    let wt = int_elem(2 * eb).ty();
                    (self.b.extract(a, 0), self.b.extract(a, 1), wt)
                } else {
                    let ev = self.b.shuffle(a, a, (0..n / 2).map(|i| 2 * i).collect());
                    let od = self.b.shuffle(a, a, (0..n / 2).map(|i| 2 * i + 1).collect());
                    (ev, od, Ty::vec(int_elem(2 * eb), it.lanes() / 2))
                };
                let k = if signed { Cast::Sext } else { Cast::Zext };
                let (ev, od) = (self.b.cast(k, ev, wt), self.b.cast(k, od, wt));
                let s = self.b.add(ev, od);
                if matches!(op, V2::Sadalp | V2::Uadalp) {
                    let d = self.vread(rd, wt);
                    self.b.add(d, s)
                } else {
                    s
                }
            }
            V2::Cls => {
                let a = self.vread(rn, it);
                let one = self.kv(it, 1);
                let s = self.b.ashr(a, one);
                let x = self.b.xor(a, s);
                let c = self.b.un(UnOp::Clz, x);
                self.b.sub(c, one)
            }
            V2::Clz | V2::Cnt | V2::Not | V2::Rbit => {
                let it = if matches!(op, V2::Clz) { it } else { Ty::Vec(Elem::I8, if sh.q { 16 } else { 8 }) };
                let a = self.vread(rn, it);
                let u = match op {
                    V2::Clz => UnOp::Clz,
                    V2::Cnt => UnOp::Popcnt,
                    V2::Not => UnOp::Not,
                    _ => UnOp::Rbit,
                };
                self.b.un(u, a)
            }
            V2::Sqabs | V2::Sqneg | V2::Abs | V2::Neg => {
                let a = self.vread(rn, it);
                let z = self.zero(it);
                match op {
                    V2::Sqneg => self.b.bin(BinOp::SsubSat, z, a),
                    V2::Sqabs => {
                        let n = self.b.bin(BinOp::SsubSat, z, a);
                        self.b.bin(BinOp::Smax, a, n)
                    }
                    V2::Neg => self.b.sub(z, a),
                    _ => {
                        let n = self.b.sub(z, a);
                        let neg = self.b.cmp(Pred::Slt, a, z);
                        self.b.select(neg, n, a)
                    }
                }
            }
            V2::Cmgt0 | V2::Cmge0 | V2::Cmeq0 | V2::Cmle0 | V2::Cmlt0 => {
                let a = self.vread(rn, it);
                let z = self.zero(it);
                let p = match op {
                    V2::Cmgt0 => Pred::Sgt,
                    V2::Cmge0 => Pred::Sge,
                    V2::Cmeq0 => Pred::Eq,
                    V2::Cmle0 => Pred::Sle,
                    _ => Pred::Slt,
                };
                self.icmp_mask(p, a, z)
            }
            V2::Xtn | V2::Sqxtn | V2::Uqxtn | V2::Sqxtun => {
                let n = if sh.scalar { 1 } else { 64 / eb };
                let src = self.vread(rn, Ty::vec(int_elem(2 * eb), n));
                let v = match op {
                    V2::Xtn => src,
                    V2::Sqxtn => self.clamp_s(src, eb, false),
                    V2::Sqxtun => self.clamp_s(src, eb, true),
                    _ => self.clamp_u(src, eb),
                };
                let v = self.b.trunc(v, Ty::vec(int_elem(eb), n));
                return self.write_narrow(rd, v, sh.q && !sh.scalar);
            }
            V2::Shll => {
                let a = self.vhalf(rn, int_elem(eb), sh.q);
                let wt = Ty::vec(int_elem(2 * eb), 64 / eb);
                let w = self.b.zext(a, wt);
                let k = self.kv(wt, eb as u128);
                self.b.shl(w, k)
            }
            V2::Fcvtn => {
                let n = 64 / eb;
                let src = self.vread(rn, Ty::vec(float_elem(2 * eb), n));
                let v = self.b.cast(Cast::FpTrunc, src, Ty::vec(float_elem(eb), n));
                return self.write_narrow(rd, v, sh.q);
            }
            V2::Fcvtl => {
                let a = self.vhalf(rn, float_elem(eb), sh.q);
                self.b.cast(Cast::FpExt, a, Ty::vec(float_elem(2 * eb), 64 / eb))
            }
            _ => {
                let t = fty(sh);
                let a = self.vread(rn, t);
                let z = self.zero(t);
                match op {
                    V2::Frint(r) => self.b.fun(FUnOp::Round(rnd(r)), a),
                    V2::FcvtS(r) => self.f2i(a, r, true),
                    V2::FcvtU(r) => self.f2i(a, r, false),
                    V2::Scvtf | V2::Ucvtf => {
                        let x = self.vread(rn, it);
                        self.i2f(x, op == V2::Scvtf, t)
                    }
                    V2::Frecpe => self.b.fun(FUnOp::RecipEst, a),
                    V2::Frsqrte => self.b.fun(FUnOp::RsqrtEst, a),
                    V2::Fcmgt0 => self.fcmp_mask(FPred::Gt, a, z),
                    V2::Fcmge0 => self.fcmp_mask(FPred::Ge, a, z),
                    V2::Fcmeq0 => self.fcmp_mask(FPred::Eq, a, z),
                    V2::Fcmle0 => self.fcmp_mask(FPred::Le, a, z),
                    V2::Fcmlt0 => self.fcmp_mask(FPred::Lt, a, z),
                    V2::Fabs => self.b.fun(FUnOp::Abs, a),
                    V2::Fneg => self.b.fun(FUnOp::Neg, a),
                    V2::Fsqrt => self.b.fun(FUnOp::Sqrt, a),
                    _ => unreachable!("{op:?}"),
                }
            }
        };
        self.vwrite(rd, r);
    }

    /// Long and wide ops. `b` is the second operand's narrow half (a register half, or a lane
    /// splat for the by-element forms).
    #[allow(clippy::too_many_arguments)]
    fn vd(&mut self, q: bool, es: u8, op: VD, rd: u8, rn: u8, rm: u8, b: Val) {
        let eb = 8u32 << es;
        let (ne, we) = (int_elem(eb), int_elem(2 * eb));
        let n = 64 / eb;
        let wt = Ty::vec(we, n);
        let signed = matches!(
            op,
            VD::Saddl
                | VD::Saddw
                | VD::Ssubl
                | VD::Ssubw
                | VD::Sabal
                | VD::Sabdl
                | VD::Smlal
                | VD::Smlsl
                | VD::Smull
                | VD::Sqdmull
                | VD::Sqdmlal
                | VD::Sqdmlsl
        );
        let k = if signed { Cast::Sext } else { Cast::Zext };
        if matches!(op, VD::Addhn | VD::Raddhn | VD::Subhn | VD::Rsubhn) {
            let a = self.vread(rn, wt);
            let bw = self.vread(rm, wt);
            let s = if matches!(op, VD::Addhn | VD::Raddhn) { self.b.add(a, bw) } else { self.b.sub(a, bw) };
            let s = if matches!(op, VD::Raddhn | VD::Rsubhn) {
                let r = self.kv(wt, 1u128 << (eb - 1));
                self.b.add(s, r)
            } else {
                s
            };
            let kk = self.kv(wt, eb as u128);
            let s = self.b.lshr(s, kk);
            let v = self.b.trunc(s, Ty::vec(ne, n));
            return self.write_narrow(rd, v, q);
        }
        let a = if matches!(op, VD::Saddw | VD::Uaddw | VD::Ssubw | VD::Usubw) {
            self.vread(rn, wt)
        } else {
            let h = self.vhalf(rn, ne, q);
            if matches!(op, VD::Sabal | VD::Uabal | VD::Sabdl | VD::Uabdl) { h } else { self.b.cast(k, h, wt) }
        };
        let r = match op {
            VD::Saddl | VD::Uaddl | VD::Saddw | VD::Uaddw => {
                let bw = self.b.cast(k, b, wt);
                self.b.add(a, bw)
            }
            VD::Ssubl | VD::Usubl | VD::Ssubw | VD::Usubw => {
                let bw = self.b.cast(k, b, wt);
                self.b.sub(a, bw)
            }
            VD::Sabal | VD::Uabal | VD::Sabdl | VD::Uabdl => {
                let d = self.abd(a, b, signed);
                let d = self.b.zext(d, wt);
                if matches!(op, VD::Sabal | VD::Uabal) {
                    let acc = self.vread(rd, wt);
                    self.b.add(acc, d)
                } else {
                    d
                }
            }
            VD::Smull | VD::Umull | VD::Smlal | VD::Umlal | VD::Smlsl | VD::Umlsl => {
                let bw = self.b.cast(k, b, wt);
                let p = self.b.mul(a, bw);
                match op {
                    VD::Smlal | VD::Umlal => {
                        let acc = self.vread(rd, wt);
                        self.b.add(acc, p)
                    }
                    VD::Smlsl | VD::Umlsl => {
                        let acc = self.vread(rd, wt);
                        self.b.sub(acc, p)
                    }
                    _ => p,
                }
            }
            VD::Sqdmull | VD::Sqdmlal | VD::Sqdmlsl => {
                let bw = self.b.cast(k, b, wt);
                let p = self.b.mul(a, bw);
                let p = self.b.bin(BinOp::SaddSat, p, p);
                match op {
                    VD::Sqdmlal => {
                        let acc = self.vread(rd, wt);
                        self.b.bin(BinOp::SaddSat, acc, p)
                    }
                    VD::Sqdmlsl => {
                        let acc = self.vread(rd, wt);
                        self.b.bin(BinOp::SsubSat, acc, p)
                    }
                    _ => p,
                }
            }
            _ => unreachable!(),
        };
        self.vwrite(rd, r);
    }

    fn across(&mut self, q: bool, es: u8, op: Across, rd: u8, rn: u8) {
        let sh = Shape::vec(q, es as u32);
        let eb = sh.ebits();
        let r = match op {
            Across::Addv | Across::Smaxv | Across::Sminv | Across::Umaxv | Across::Uminv | Across::Addp => {
                let a = self.vread(rn, ity(sh));
                let bop = match op {
                    Across::Addv | Across::Addp => BinOp::Add,
                    Across::Smaxv => BinOp::Smax,
                    Across::Sminv => BinOp::Smin,
                    Across::Umaxv => BinOp::Umax,
                    _ => BinOp::Umin,
                };
                self.reduce(a, &move |l: &mut Self, x, y| l.b.bin(bop, x, y))
            }
            Across::Saddlv | Across::Uaddlv => {
                let a = self.vread(rn, ity(sh));
                let k = if op == Across::Saddlv { Cast::Sext } else { Cast::Zext };
                let we = int_elem(2 * eb);
                let wide = if sh.lanes() * 2 * eb > 128 {
                    let (lo, hi) = self.split(a);
                    let wt = self.b.ty(lo).with_elem(we);
                    let (lo, hi) = (self.b.cast(k, lo, wt), self.b.cast(k, hi, wt));
                    self.b.add(lo, hi)
                } else {
                    let wt = ity(sh).with_elem(we);
                    self.b.cast(k, a, wt)
                };
                self.reduce(wide, &|l: &mut Self, x, y| l.b.add(x, y))
            }
            _ => {
                let a = self.vread(rn, fty(sh));
                let f = match op {
                    Across::Fmaxv => FBinOp::Max,
                    Across::Fminv => FBinOp::Min,
                    Across::Fmaxnmv => FBinOp::MaxNum,
                    Across::Fminnmv => FBinOp::MinNum,
                    _ => FBinOp::Add,
                };
                self.reduce(a, &move |l: &mut Self, x, y| l.b.fbin(f, x, y))
            }
        };
        self.vwrite(rd, r);
    }

    fn shift(&mut self, sh: Shape, op: Sh, s: u32, rd: u8, rn: u8) {
        let eb = sh.ebits();
        let it = ity(sh);
        let narrow = matches!(
            op,
            Sh::Shrn | Sh::Rshrn | Sh::Sqshrn | Sh::Uqshrn | Sh::Sqrshrn | Sh::Uqrshrn | Sh::Sqshrun | Sh::Sqrshrun
        );
        if narrow {
            let n = if sh.scalar { 1 } else { 64 / eb };
            let src = self.vread(rn, Ty::vec(int_elem(2 * eb), n));
            let signed = matches!(op, Sh::Sqshrn | Sh::Sqrshrn | Sh::Sqshrun | Sh::Sqrshrun);
            let round = matches!(op, Sh::Rshrn | Sh::Sqrshrn | Sh::Uqrshrn | Sh::Sqrshrun);
            let v = self.shr_imm(src, s, signed, round);
            let v = match op {
                Sh::Shrn | Sh::Rshrn => v,
                Sh::Sqshrn | Sh::Sqrshrn => self.clamp_s(v, eb, false),
                Sh::Sqshrun | Sh::Sqrshrun => self.clamp_s(v, eb, true),
                _ => self.clamp_u(v, eb),
            };
            let v = self.b.trunc(v, Ty::vec(int_elem(eb), n));
            return self.write_narrow(rd, v, sh.q && !sh.scalar);
        }
        let r = match op {
            Sh::Sshr | Sh::Ushr | Sh::Srshr | Sh::Urshr => {
                let a = self.vread(rn, it);
                self.shr_imm(a, s, matches!(op, Sh::Sshr | Sh::Srshr), matches!(op, Sh::Srshr | Sh::Urshr))
            }
            Sh::Ssra | Sh::Usra | Sh::Srsra | Sh::Ursra => {
                let a = self.vread(rn, it);
                let d = self.vread(rd, it);
                let x = self.shr_imm(a, s, matches!(op, Sh::Ssra | Sh::Srsra), matches!(op, Sh::Srsra | Sh::Ursra));
                self.b.add(d, x)
            }
            Sh::Shl => {
                let a = self.vread(rn, it);
                let k = self.kv(it, s as u128);
                self.b.shl(a, k)
            }
            Sh::Sli => {
                let a = self.vread(rn, it);
                let d = self.vread(rd, it);
                let k = self.kv(it, s as u128);
                let x = self.b.shl(a, k);
                let keep = self.kv(it, !(it.scalar().mask() << s) & it.scalar().mask());
                let d = self.b.and(d, keep);
                self.b.or(d, x)
            }
            Sh::Sri => {
                let d = self.vread(rd, it);
                if s >= eb {
                    d
                } else {
                    let a = self.vread(rn, it);
                    let k = self.kv(it, s as u128);
                    let x = self.b.lshr(a, k);
                    let keep = self.kv(it, !(it.scalar().mask() >> s) & it.scalar().mask());
                    let d = self.b.and(d, keep);
                    self.b.or(d, x)
                }
            }
            Sh::Sqshl | Sh::Uqshl | Sh::Sqshlu => {
                let a = self.vread(rn, it);
                let k = self.kv(it, s as u128);
                let shifted = self.b.shl(a, k);
                let m = it.scalar().mask();
                let smax = m >> 1;
                let smin = !smax & m;
                match op {
                    Sh::Sqshl => {
                        let hi = self.kv(it, smax >> s);
                        let lo = self.kv(it, (((smin << (128 - eb)) as i128 >> s) as u128 >> (128 - eb)) & m);
                        let (maxv, minv) = (self.kv(it, smax), self.kv(it, smin));
                        let over = self.b.cmp(Pred::Sgt, a, hi);
                        let under = self.b.cmp(Pred::Slt, a, lo);
                        let r = self.b.select(under, minv, shifted);
                        self.b.select(over, maxv, r)
                    }
                    _ => {
                        let hi = self.kv(it, m >> s);
                        let maxv = self.kv(it, m);
                        let over = self.b.cmp(Pred::Ugt, a, hi);
                        let r = self.b.select(over, maxv, shifted);
                        if op == Sh::Sqshlu {
                            let z = self.zero(it);
                            let neg = self.b.cmp(Pred::Slt, a, z);
                            self.b.select(neg, z, r)
                        } else {
                            r
                        }
                    }
                }
            }
            Sh::Sshll | Sh::Ushll => {
                let a = self.vhalf(rn, int_elem(eb), sh.q);
                let wt = Ty::vec(int_elem(2 * eb), 64 / eb);
                let w = if op == Sh::Sshll { self.b.sext(a, wt) } else { self.b.zext(a, wt) };
                if s == 0 {
                    w
                } else {
                    let k = self.kv(wt, s as u128);
                    self.b.shl(w, k)
                }
            }
            Sh::Scvtf | Sh::Ucvtf => {
                let a = self.vread(rn, it);
                let t = fty(sh);
                let f = self.i2f(a, op == Sh::Scvtf, t);
                let k = self.kv(t, pow2(t.scalar(), -(s as i32)));
                self.b.fbin(FBinOp::Mul, f, k)
            }
            Sh::Fcvtzs | Sh::Fcvtzu => {
                let t = fty(sh);
                let a = self.vread(rn, t);
                let k = self.kv(t, pow2(t.scalar(), s as i32));
                let x = self.b.fbin(FBinOp::Mul, a, k);
                self.f2i(x, Rnd::Zero, op == Sh::Fcvtzs)
            }
            _ => unreachable!("{op:?}"),
        };
        self.vwrite(rd, r);
    }

    fn index(&mut self, sh: Shape, op: VI, rd: u8, rn: u8, rm: u8, idx: u8) {
        let eb = sh.ebits();
        let fp = matches!(op, VI::Fmul | VI::Fmla | VI::Fmls | VI::Fmulx);
        let e = if fp { float_elem(eb) } else { int_elem(eb) };
        let src = self.full(rm, int_elem(eb));
        let x = self.b.extract(src, idx as u32);
        let x = self.b.bitcast(x, e.ty());
        if sh.scalar && matches!(op, VI::Sqdmull | VI::Sqdmlal | VI::Sqdmlsl) {
            // Scalar long forms: one element of each source, a double-width destination.
            let wt = Ty::vec(int_elem(2 * eb), 1);
            let a = self.vread(rn, Ty::vec(int_elem(eb), 1));
            let a = self.b.cast(Cast::Sext, a, wt);
            let bv = self.b.bitcast(x, Ty::vec(int_elem(eb), 1));
            let bw = self.b.cast(Cast::Sext, bv, wt);
            let p = self.b.mul(a, bw);
            let p = self.b.bin(BinOp::SaddSat, p, p);
            let r = match op {
                VI::Sqdmull => p,
                VI::Sqdmlal => {
                    let acc = self.vread(rd, wt);
                    self.b.bin(BinOp::SaddSat, acc, p)
                }
                _ => {
                    let acc = self.vread(rd, wt);
                    self.b.bin(BinOp::SsubSat, acc, p)
                }
            };
            return self.vwrite(rd, r);
        }
        let long = matches!(
            op,
            VI::Smull
                | VI::Umull
                | VI::Smlal
                | VI::Umlal
                | VI::Smlsl
                | VI::Umlsl
                | VI::Sqdmull
                | VI::Sqdmlal
                | VI::Sqdmlsl
        );
        if long {
            let n = 64 / eb;
            let b = self.b.splat(x, n);
            let vop = match op {
                VI::Smull => VD::Smull,
                VI::Umull => VD::Umull,
                VI::Smlal => VD::Smlal,
                VI::Umlal => VD::Umlal,
                VI::Smlsl => VD::Smlsl,
                VI::Umlsl => VD::Umlsl,
                VI::Sqdmull => VD::Sqdmull,
                VI::Sqdmlal => VD::Sqdmlal,
                _ => VD::Sqdmlsl,
            };
            return self.vd(sh.q, sh.es, vop, rd, rn, rm, b);
        }
        let ty = Ty::vec(e, sh.lanes());
        let a = self.vread(rn, ty);
        let b = if sh.lanes() == 1 { x } else { self.b.splat(x, sh.lanes()) };
        let r = match op {
            VI::Mul => self.b.mul(a, b),
            VI::Mla | VI::Mls => {
                let d = self.vread(rd, ty);
                let p = self.b.mul(a, b);
                if op == VI::Mla { self.b.add(d, p) } else { self.b.sub(d, p) }
            }
            VI::Sqdmulh | VI::Sqrdmulh => self.sqdmulh(a, b, op == VI::Sqrdmulh),
            VI::Sqrdmlah | VI::Sqrdmlsh => {
                let d = self.vread(rd, ty);
                self.sqrdmlh_acc(d, a, b, op == VI::Sqrdmlsh)
            }
            VI::Sqdmull
            | VI::Sqdmlal
            | VI::Sqdmlsl
            | VI::Smull
            | VI::Umull
            | VI::Smlal
            | VI::Umlal
            | VI::Smlsl
            | VI::Umlsl => {
                unreachable!("long forms are lowered above")
            }
            VI::Fmul => self.b.fbin(FBinOp::Mul, a, b),
            VI::Fmulx => self.fmulx(a, b),
            VI::Fmla | VI::Fmls => {
                let d = self.vread(rd, ty);
                let a = if op == VI::Fmls { self.b.fun(FUnOp::Neg, a) } else { a };
                self.b.fma(a, b, d)
            }
        };
        self.vwrite(rd, r);
    }
}
