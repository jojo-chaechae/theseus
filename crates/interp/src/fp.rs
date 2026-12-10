//! Floating-point semantics on raw bits: what the LLVM back end gets from LLVM, computed here for
//! the interpreter. Binary16 is conversions only; Arm's estimates are bit exact.

use gir::{Cast, FBinOp, FPred, FUnOp, RoundMode, Ty};

fn f32b(v: u128) -> f32 {
    f32::from_bits(v as u32)
}

fn f64b(v: u128) -> f64 {
    f64::from_bits(v as u64)
}

/// Binary16 to binary64 (exact).
pub fn h2d(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as f64;
    match exp {
        0 => sign * frac * 2f64.powi(-24),
        0x1f if frac == 0.0 => sign * f64::INFINITY,
        0x1f => f64::from_bits(0x7ff8_0000_0000_0000 | ((h as u64 & 0x3ff) << 42) | ((h as u64 & 0x8000) << 48)),
        _ => sign * (1024.0 + frac) * 2f64.powi(exp as i32 - 25),
    }
}

/// Binary64 to binary16, rounding to nearest even.
pub fn d2h(d: f64) -> u16 {
    let b = d.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    if d.is_nan() {
        return sign | 0x7e00 | ((b >> 42) & 0x1ff) as u16;
    }
    let a = d.abs();
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    // Scale so the binary16 result's last place is 1, round there, and rebuild.
    let e = if a == 0.0 { -24 } else { (a.log2().floor() as i32).max(-14) - 10 };
    let mut e = e;
    // log2 can be off by one near powers of two: make sure a / 2^e is below 2048.
    while a / 2f64.powi(e) >= 2048.0 {
        e += 1;
    }
    let m = (a / 2f64.powi(e)).round_ties_even();
    let (m, e) = if m >= 2048.0 { (m / 2.0, e + 1) } else { (m, e) };
    let m = m as u32;
    if m == 0 {
        return sign;
    }
    if m < 1024 {
        return sign | m as u16; // subnormal (e == -24)
    }
    let exp = (e + 25) as u32;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((exp << 10) as u16) | (m as u16 & 0x3ff)
}

fn to_f64(v: u128, ty: Ty) -> f64 {
    match ty {
        Ty::F16 => h2d(v as u16),
        Ty::F32 => f32b(v) as f64,
        Ty::F64 => f64b(v),
        _ => panic!("{ty} is not a float"),
    }
}

/// Round an exactly representable-in-f64 value, or a value already rounded to binary64, to `ty`.
fn from_f64(d: f64, ty: Ty) -> u128 {
    match ty {
        Ty::F16 => d2h(d) as u128,
        Ty::F32 => (d as f32).to_bits() as u128,
        Ty::F64 => d.to_bits() as u128,
        _ => panic!("{ty} is not a float"),
    }
}

fn no_half(ty: Ty, what: &str) {
    assert!(ty != Ty::F16, "binary16 {what} is not supported by the interpreter");
}

macro_rules! per_type {
    ($ty:expr, $a:expr, |$x:ident| $body32:expr, $body64:expr) => {
        match $ty {
            Ty::F32 => {
                let $x = f32b($a);
                ($body32).to_bits() as u128
            }
            Ty::F64 => {
                let $x = f64b($a);
                ($body64).to_bits() as u128
            }
            t => panic!("{t} arithmetic is not supported by the interpreter"),
        }
    };
}

fn is_nan(v: u128, ty: Ty) -> bool {
    to_f64(v, ty).is_nan()
}

fn is_snan(v: u128, ty: Ty) -> bool {
    let q = match ty {
        Ty::F16 => 1u128 << 9,
        Ty::F32 => 1u128 << 22,
        _ => 1u128 << 51,
    };
    is_nan(v, ty) && v & q == 0
}

/// Arm's NaN propagation: a signalling NaN first, then the first quiet NaN, made quiet.
fn process_nans(a: u128, b: u128, ty: Ty) -> Option<u128> {
    let q = |v: u128| {
        v | match ty {
            Ty::F16 => 1u128 << 9,
            Ty::F32 => 1u128 << 22,
            _ => 1u128 << 51,
        }
    };
    if is_snan(a, ty) {
        Some(q(a))
    } else if is_snan(b, ty) {
        Some(q(b))
    } else if is_nan(a, ty) {
        Some(a)
    } else if is_nan(b, ty) {
        Some(b)
    } else {
        None
    }
}

pub fn fbin(op: FBinOp, a: u128, b: u128, ty: Ty) -> u128 {
    no_half(ty, "arithmetic");
    let (x, y) = (to_f64(a, ty), to_f64(b, ty));
    match op {
        FBinOp::Min | FBinOp::Max => {
            if let Some(n) = process_nans(a, b, ty) {
                return n;
            }
            let pick_a = if x == y {
                // -0 < +0
                let neg_a = (a >> (ty.bits() - 1)) & 1 == 1;
                if op == FBinOp::Min { neg_a } else { !neg_a }
            } else if op == FBinOp::Min {
                x < y
            } else {
                x > y
            };
            if pick_a { a } else { b }
        }
        FBinOp::MinNum | FBinOp::MaxNum => {
            // A quiet NaN against a number gives the number; otherwise as Min / Max.
            let (qa, qb) = (is_nan(a, ty) && !is_snan(a, ty), is_nan(b, ty) && !is_snan(b, ty));
            if qa && !is_nan(b, ty) {
                return b;
            }
            if qb && !is_nan(a, ty) {
                return a;
            }
            fbin(if op == FBinOp::MinNum { FBinOp::Min } else { FBinOp::Max }, a, b, ty)
        }
        _ => {
            if let Some(n) = process_nans(a, b, ty) {
                return n;
            }
            let (fa, fb) = (a, b);
            per_type!(
                ty,
                fa,
                |p| {
                    let q = f32b(fb);
                    match op {
                        FBinOp::Add => p + q,
                        FBinOp::Sub => p - q,
                        FBinOp::Mul => p * q,
                        _ => p / q,
                    }
                },
                {
                    let q = f64b(fb);
                    match op {
                        FBinOp::Add => p + q,
                        FBinOp::Sub => p - q,
                        FBinOp::Mul => p * q,
                        _ => p / q,
                    }
                }
            )
        }
    }
}

pub fn fma(a: u128, b: u128, c: u128, ty: Ty) -> u128 {
    no_half(ty, "fma");
    per_type!(ty, a, |p| p.mul_add(f32b(b), f32b(c)), p.mul_add(f64b(b), f64b(c)))
}

pub fn fun(op: FUnOp, a: u128, ty: Ty) -> u128 {
    let sign = 1u128 << (ty.bits() - 1);
    match op {
        FUnOp::Neg => a ^ sign,
        FUnOp::Abs => a & !sign,
        FUnOp::Sqrt => {
            no_half(ty, "sqrt");
            per_type!(ty, a, |p| p.sqrt(), p.sqrt())
        }
        FUnOp::Round(m) => {
            if ty == Ty::F16 {
                return from_f64(round(to_f64(a, ty), m), ty);
            }
            per_type!(ty, a, |p| round(p as f64, m) as f32, round(p, m))
        }
        FUnOp::RecipEst => match ty {
            Ty::F32 => recpe(a as u64, 32) as u128,
            Ty::F64 => recpe(a as u64, 64) as u128,
            _ => panic!("FRECPE of {ty} is not supported"),
        },
        FUnOp::RsqrtEst => match ty {
            Ty::F32 => rsqrte(a as u64, 32) as u128,
            Ty::F64 => rsqrte(a as u64, 64) as u128,
            _ => panic!("FRSQRTE of {ty} is not supported"),
        },
    }
}

fn round(x: f64, m: RoundMode) -> f64 {
    match m {
        RoundMode::NearestEven => x.round_ties_even(),
        RoundMode::NearestAway => x.round(),
        RoundMode::Up => x.ceil(),
        RoundMode::Down => x.floor(),
        RoundMode::Zero => x.trunc(),
    }
}

pub fn fcmp(p: FPred, a: u128, b: u128, ty: Ty) -> bool {
    let (x, y) = (to_f64(a, ty), to_f64(b, ty));
    match p {
        FPred::Eq => x == y,
        FPred::Lt => x < y,
        FPred::Le => x <= y,
        FPred::Gt => x > y,
        FPred::Ge => x >= y,
        FPred::Une => x != y,
        FPred::Uno => x.is_nan() || y.is_nan(),
    }
}

fn sext(v: u128, bits: u32) -> i128 {
    ((v << (128 - bits)) as i128) >> (128 - bits)
}

/// Conversions that involve a float, one lane.
pub fn cast(k: Cast, v: u128, from: Ty, to: Ty) -> u128 {
    match k {
        Cast::FpExt => from_f64(to_f64(v, from), to),
        Cast::FpTrunc => match (from, to) {
            (Ty::F64, Ty::F32) => (f64b(v) as f32).to_bits() as u128,
            (Ty::F64 | Ty::F32, Ty::F16) => d2h(to_f64(v, from)) as u128,
            _ => panic!("fptrunc {from} to {to}"),
        },
        Cast::SiToFp | Cast::UiToFp => {
            let signed = k == Cast::SiToFp;
            assert!(from.bits() <= 64, "int-to-float from {from}");
            match to {
                Ty::F32 if signed => (sext(v, from.bits()) as i64 as f32).to_bits() as u128,
                Ty::F32 => (v as u64 as f32).to_bits() as u128,
                Ty::F64 if signed => (sext(v, from.bits()) as i64 as f64).to_bits() as u128,
                Ty::F64 => (v as u64 as f64).to_bits() as u128,
                _ => panic!("int-to-float to {to} is not supported by the interpreter"),
            }
        }
        Cast::FpToSiSat | Cast::FpToUiSat => {
            let x = to_f64(v, from);
            let n = to.bits();
            let r: i128 = if k == Cast::FpToSiSat {
                let (lo, hi) = (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1);
                (x as i128).clamp(lo, hi)
            } else {
                let hi = if n == 128 { i128::MAX } else { (1i128 << n) - 1 };
                (x as i128).clamp(0, hi)
            };
            r as u128 & to.mask()
        }
        _ => unreachable!("{k:?} is not a float conversion"),
    }
}

fn recip_estimate(a: u64) -> u64 {
    let a = a * 2 + 1;
    let b = (1u64 << 19) / a;
    b.div_ceil(2)
}

fn rsqrt_estimate_slow(a: u64) -> u64 {
    // In units of 1/512 (below 0.5) or 1/256, rounded to nearest.
    let a = if a < 256 { a * 2 + 1 } else { (((a >> 1) << 1) + 1) * 2 };
    let mut b = 512u64;
    while a * (b + 1) * (b + 1) < 1 << 28 {
        b += 1;
    }
    b.div_ceil(2)
}

/// The estimate only has 384 distinct inputs (128..512); the search above is a loop of up to
/// 256 steps, and guests call FRSQRTE constantly, so it is tabulated once.
fn rsqrt_estimate(a: u64) -> u64 {
    static TABLE: std::sync::OnceLock<[u16; 512]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u16; 512];
        for (i, e) in t.iter_mut().enumerate().skip(128) {
            *e = rsqrt_estimate_slow(i as u64) as u16;
        }
        t
    });
    t[a as usize] as u64
}

/// FRECPE on a binary32 (`n` = 32) or binary64 value, round to nearest, no flush to zero.
pub fn recpe(op: u64, n: u32) -> u64 {
    let (ebits, fbits) = if n == 32 { (8, 23) } else { (11, 52) };
    let sign = op >> (n - 1) & 1;
    let exp_f = (op >> fbits) & ((1 << ebits) - 1);
    let frac_f = op & ((1u64 << fbits) - 1);
    let emax = (1 << ebits) - 1;
    let signbit = sign << (n - 1);
    let inf = signbit | emax << fbits;
    if exp_f == emax {
        return if frac_f != 0 { op | 1 << (fbits - 1) } else { signbit };
    }
    if exp_f == 0 && frac_f == 0 {
        return inf;
    }
    // |op| < 2^-128 (binary32) / 2^-1024 (binary64): the reciprocal overflows.
    if exp_f == 0 && frac_f < 1 << (fbits - 2) {
        return inf;
    }
    let mut fraction = frac_f << (52 - fbits);
    let mut exp = exp_f as i64;
    if exp == 0 {
        if fraction >> 51 & 1 == 0 {
            exp = -1;
            fraction = (fraction << 2) & ((1 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1 << 52) - 1);
        }
    }
    let scaled = 256 | fraction >> 44;
    let mut result_exp = if n == 32 { 253 - exp } else { 2045 - exp };
    let estimate = recip_estimate(scaled);
    let mut fraction = (estimate & 0xff) << 44;
    if result_exp == 0 {
        fraction = 1 << 51 | fraction >> 1;
    } else if result_exp == -1 {
        fraction = 1 << 50 | fraction >> 2;
        result_exp = 0;
    }
    signbit | (result_exp as u64) << fbits | fraction >> (52 - fbits)
}

/// FRSQRTE on a binary32 (`n` = 32) or binary64 value.
pub fn rsqrte(op: u64, n: u32) -> u64 {
    let (ebits, fbits) = if n == 32 { (8, 23) } else { (11, 52) };
    let sign = op >> (n - 1) & 1;
    let exp_f = (op >> fbits) & ((1 << ebits) - 1);
    let frac_f = op & ((1u64 << fbits) - 1);
    let emax = (1 << ebits) - 1;
    if exp_f == emax && frac_f != 0 {
        return op | 1 << (fbits - 1);
    }
    if exp_f == 0 && frac_f == 0 {
        return sign << (n - 1) | emax << fbits;
    }
    if sign == 1 {
        return emax << fbits | 1 << (fbits - 1); // default NaN
    }
    if exp_f == emax {
        return 0;
    }
    let mut fraction = frac_f << (52 - fbits);
    let mut exp = exp_f as i64;
    if exp == 0 {
        while fraction >> 51 & 1 == 0 {
            fraction = (fraction << 1) & ((1 << 52) - 1);
            exp -= 1;
        }
        fraction = (fraction << 1) & ((1 << 52) - 1);
    }
    // 0.25 <= scaled/512 < 1 with the exponent's parity kept.
    let scaled = if exp & 1 == 0 { 256 | fraction >> 44 } else { 128 | fraction >> 45 };
    let result_exp = if n == 32 { (380 - exp) / 2 } else { (3068 - exp) / 2 };
    let estimate = rsqrt_estimate(scaled);
    (result_exp as u64) << fbits | (estimate & 0xff) << (fbits - 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversions() {
        for (h, d) in [
            (0x3c00u16, 1.0f64),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x0001, 2f64.powi(-24)),
            (0x0400, 2f64.powi(-14)),
            (0x3555, 0.333251953125),
        ] {
            assert_eq!(h2d(h), d, "{h:#x}");
            assert_eq!(d2h(d), h, "{d}");
        }
        assert_eq!(d2h(65520.0), 0x7c00);
        assert_eq!(d2h(1.0 + 2f64.powi(-11)), 0x3c00); // tie to even
        assert_eq!(d2h(1.0 + 3.0 * 2f64.powi(-11)), 0x3c02);
        assert_eq!(d2h(2f64.powi(-25)), 0); // tie to even: 0
        assert_eq!(d2h(2f64.powi(-25) * 1.5), 1);
        assert_eq!(d2h(-0.0), 0x8000);
    }

    #[test]
    fn estimates() {
        // Worked through the Arm pseudocode by hand; the difftests check the rest against qemu.
        assert_eq!(recpe(1.0f32.to_bits() as u64, 32), 0x3f7f8000);
        assert_eq!(recpe(3.0f32.to_bits() as u64, 32), 0x3eaa8000);
        assert_eq!(rsqrte(1.0f32.to_bits() as u64, 32), 0x3f7f8000);
        assert_eq!(rsqrte(4.0f32.to_bits() as u64, 32), 0x3eff8000);
        for a in 128..512 {
            assert_eq!(rsqrt_estimate(a), rsqrt_estimate_slow(a), "{a}");
        }
    }

    #[test]
    fn min_max_and_saturation() {
        let t = Ty::F32;
        let b = |x: f32| x.to_bits() as u128;
        assert_eq!(fbin(FBinOp::Min, b(0.0), b(-0.0), t), b(-0.0));
        assert_eq!(fbin(FBinOp::Max, b(-0.0), b(0.0), t), b(0.0));
        assert!(f32b(fbin(FBinOp::Min, b(f32::NAN), b(1.0), t)).is_nan());
        assert_eq!(fbin(FBinOp::MinNum, b(f32::NAN), b(1.0), t), b(1.0));
        assert_eq!(cast(Cast::FpToSiSat, b(3e9), t, Ty::I32), 0x7fff_ffff);
        assert_eq!(cast(Cast::FpToSiSat, b(f32::NAN), t, Ty::I32), 0);
        assert_eq!(cast(Cast::FpToUiSat, b(-5.0), t, Ty::I32), 0);
        assert_eq!(cast(Cast::FpToSiSat, b(-2.5), t, Ty::I64), (-2i64) as u64 as u128);
    }
}
