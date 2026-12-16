//! Decoder for the scalar floating-point and Advanced SIMD instructions (ARMv8.0, no FP16
//! arithmetic, no crypto yet) and the SIMD&FP loads and stores.
//!
//! Element sizes are log2 of the byte size: 0 = B, 1 = H, 2 = S, 3 = D. A [`Shape`] is a whole
//! vector register (`q`: 128 bits, else the low 64) or, for the scalar forms, one element.

use crate::decode::{Addr, Extend, IdxMode, Kind, Reg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub q: bool,
    pub es: u8,
    pub scalar: bool,
}

impl Shape {
    pub fn vec(q: bool, es: u32) -> Shape {
        Shape { q, es: es as u8, scalar: false }
    }

    pub fn scalar(es: u32) -> Shape {
        Shape { q: false, es: es as u8, scalar: true }
    }

    pub fn lanes(self) -> u32 {
        if self.scalar { 1 } else { (if self.q { 16 } else { 8 }) >> self.es }
    }

    pub fn ebits(self) -> u32 {
        8 << self.es
    }
}

/// Rounding of a float-to-integer conversion or a round-to-integral.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rnd {
    /// To nearest, ties to even (N, and X / I in the default FP mode).
    Even,
    /// To nearest, ties away (A).
    Away,
    /// Toward +inf (P).
    Up,
    /// Toward -inf (M).
    Down,
    /// Toward zero (Z).
    Zero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Post {
    None,
    /// Post-increment by the bytes transferred.
    Imm,
    Reg(Reg),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F1 {
    Mov,
    Abs,
    Neg,
    Sqrt,
    /// Convert to the element size `es` (1 = H, 2 = S, 3 = D).
    Cvt(u8),
    Rint(Rnd),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F2 {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
    MaxNm,
    MinNm,
    NMul,
}

/// Three registers of the same shape (vector and scalar forms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V3 {
    Add,
    Sub,
    Mul,
    Mla,
    Mls,
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
    Smax,
    Smin,
    Umax,
    Umin,
    Sabd,
    Uabd,
    Saba,
    Uaba,
    Shadd,
    Uhadd,
    Srhadd,
    Urhadd,
    Shsub,
    Uhsub,
    Sqadd,
    Uqadd,
    Sqsub,
    Uqsub,
    Cmeq,
    Cmgt,
    Cmge,
    Cmhi,
    Cmhs,
    Cmtst,
    Sshl,
    Ushl,
    Srshl,
    Urshl,
    Sqshl,
    Uqshl,
    Sqrshl,
    Uqrshl,
    Pmul,
    Addp,
    Smaxp,
    Sminp,
    Umaxp,
    Uminp,
    Sqdmulh,
    Sqrdmulh,
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmax,
    Fmin,
    Fmaxnm,
    Fminnm,
    Fmla,
    Fmls,
    Fabd,
    Fcmeq,
    Fcmge,
    Fcmgt,
    Facge,
    Facgt,
    Faddp,
    Fmaxp,
    Fminp,
    Fmaxnmp,
    Fminnmp,
    Fmulx,
    Frecps,
    Frsqrts,
}

/// Two-register miscellaneous (vector and scalar forms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2 {
    Rev64,
    Rev32,
    Rev16,
    Saddlp,
    Uaddlp,
    Sadalp,
    Uadalp,
    Cls,
    Clz,
    Cnt,
    Not,
    Rbit,
    Sqabs,
    Sqneg,
    Abs,
    Neg,
    Cmgt0,
    Cmge0,
    Cmeq0,
    Cmle0,
    Cmlt0,
    /// Narrowing (`es` is the narrow size; Q writes the upper half).
    Xtn,
    Sqxtn,
    Uqxtn,
    Sqxtun,
    /// Shift left long by the element size.
    Shll,
    Fcvtn,
    Fcvtl,
    Frint(Rnd),
    FcvtS(Rnd),
    FcvtU(Rnd),
    Scvtf,
    Ucvtf,
    Frecpe,
    Frsqrte,
    Fcmgt0,
    Fcmge0,
    Fcmeq0,
    Fcmle0,
    Fcmlt0,
    Fabs,
    Fneg,
    Fsqrt,
}

/// Three registers, wide or long (`es` is the narrow element size; Q uses the upper halves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VD {
    /// Polynomial multiply long: 8-bit lanes, or one 64-bit lane (`es` 3).
    Pmull,
    Saddl,
    Uaddl,
    Saddw,
    Uaddw,
    Ssubl,
    Usubl,
    Ssubw,
    Usubw,
    Addhn,
    Raddhn,
    Subhn,
    Rsubhn,
    Sabal,
    Uabal,
    Sabdl,
    Uabdl,
    Smlal,
    Umlal,
    Smlsl,
    Umlsl,
    Smull,
    Umull,
    Sqdmull,
    Sqdmlal,
    Sqdmlsl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Across {
    Addv,
    Saddlv,
    Uaddlv,
    Smaxv,
    Sminv,
    Umaxv,
    Uminv,
    Fmaxv,
    Fminv,
    Fmaxnmv,
    Fminnmv,
    /// The scalar pairwise forms: two lanes.
    Addp,
    Faddp,
}

/// Shift by immediate. For the narrowing forms `es` is the narrow size, for the long forms the
/// source size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sh {
    Sshr,
    Ushr,
    Ssra,
    Usra,
    Srshr,
    Urshr,
    Srsra,
    Ursra,
    Shl,
    Sli,
    Sri,
    Sqshl,
    Uqshl,
    Sqshlu,
    Shrn,
    Rshrn,
    Sqshrn,
    Uqshrn,
    Sqrshrn,
    Uqrshrn,
    Sqshrun,
    Sqrshrun,
    Sshll,
    Ushll,
    /// Fixed point with `shift` fraction bits.
    Scvtf,
    Ucvtf,
    Fcvtzs,
    Fcvtzu,
}

/// By element: the second operand is lane `idx` of `rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VI {
    Mul,
    Mla,
    Mls,
    Smull,
    Umull,
    Smlal,
    Umlal,
    Smlsl,
    Umlsl,
    Sqdmulh,
    Sqrdmulh,
    Sqdmull,
    Sqdmlal,
    Sqdmlsl,
    Sqrdmlah,
    Sqrdmlsh,
    Fmul,
    Fmla,
    Fmls,
    Fmulx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Perm {
    Uzp1,
    Uzp2,
    Trn1,
    Trn2,
    Zip1,
    Zip2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simd {
    /// AES, SHA-1 and SHA-256 instructions: a [`crate::helpers`] id and the registers.
    Crypto {
        id: u32,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// LDR / STR of a SIMD&FP register (`size` 1..16 bytes).
    Load {
        rt: u8,
        size: u32,
        addr: Addr,
    },
    Store {
        rt: u8,
        size: u32,
        addr: Addr,
    },
    Pair {
        load: bool,
        size: u32,
        rt: u8,
        rt2: u8,
        base: Reg,
        off: i64,
        mode: IdxMode,
    },
    /// LD1..LD4 / ST1..ST4 multiple structures: `regs` registers from `rt` (mod 32), `selem`-way
    /// interleaved.
    Multi {
        load: bool,
        q: bool,
        es: u8,
        selem: u8,
        regs: u8,
        rt: u8,
        rn: Reg,
        post: Post,
    },
    /// One lane of `selem` registers, or LDnR (`replicate`, all lanes of a `q`-sized vector).
    Single {
        load: bool,
        q: bool,
        es: u8,
        selem: u8,
        idx: u8,
        replicate: bool,
        rt: u8,
        rn: Reg,
        post: Post,
    },

    FImm {
        es: u8,
        rd: u8,
        bits: u64,
    },
    F1 {
        es: u8,
        op: F1,
        rd: u8,
        rn: u8,
    },
    F2 {
        es: u8,
        op: F2,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// FMADD (neg_prod, neg_acc = false), FMSUB (true, false), FNMADD (true, true), FNMSUB (false, true).
    F3 {
        es: u8,
        neg_prod: bool,
        neg_acc: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },
    FCmp {
        es: u8,
        rn: u8,
        rm: Option<u8>,
    },
    FCcmp {
        es: u8,
        rn: u8,
        rm: u8,
        nzcv: u32,
        cond: u32,
    },
    FCsel {
        es: u8,
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u32,
    },
    /// SCVTF / UCVTF from a general register (`sf`: 64-bit), `fbits` fraction bits.
    IntToFp {
        sf: bool,
        es: u8,
        signed: bool,
        fbits: u8,
        rd: u8,
        rn: Reg,
    },
    /// FCVT[NPMZA][SU] to a general register.
    FpToInt {
        sf: bool,
        es: u8,
        signed: bool,
        rnd: Rnd,
        fbits: u8,
        rd: Reg,
        rn: u8,
    },
    /// FMOV between a general register and the low 32/64 bits (`top`: bits 127:64) of a V register.
    FMovGp {
        to_gp: bool,
        sf: bool,
        top: bool,
        gp: Reg,
        v: u8,
    },

    V3 {
        sh: Shape,
        op: V3,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    V2 {
        sh: Shape,
        op: V2,
        rd: u8,
        rn: u8,
    },
    VD {
        q: bool,
        es: u8,
        op: VD,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Across {
        q: bool,
        es: u8,
        op: Across,
        rd: u8,
        rn: u8,
    },
    Shift {
        sh: Shape,
        op: Sh,
        shift: u8,
        rd: u8,
        rn: u8,
    },
    Index {
        sh: Shape,
        op: VI,
        rd: u8,
        rn: u8,
        rm: u8,
        idx: u8,
    },
    /// DUP from a lane (`scalar`: the scalar DUP / MOV Vd, Vn.T[i]).
    DupElem {
        sh: Shape,
        rd: u8,
        rn: u8,
        idx: u8,
    },
    DupGp {
        q: bool,
        es: u8,
        rd: u8,
        rn: Reg,
    },
    InsElem {
        es: u8,
        rd: u8,
        idx: u8,
        rn: u8,
        idx2: u8,
    },
    InsGp {
        es: u8,
        rd: u8,
        idx: u8,
        rn: Reg,
    },
    /// UMOV / SMOV (`to64`: X destination).
    Mov {
        es: u8,
        signed: bool,
        to64: bool,
        rd: Reg,
        rn: u8,
        idx: u8,
    },
    Perm {
        q: bool,
        es: u8,
        op: Perm,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Ext {
        q: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        idx: u8,
    },
    Tbl {
        q: bool,
        tbx: bool,
        len: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// MOVI / MVNI / ORR / BIC / FMOV (vector, immediate): `imm` is one lane of size `es`; `op`
    /// 0 = move, 1 = or, 2 = and-not.
    VImm {
        q: bool,
        es: u8,
        op: u8,
        imm: u64,
        rd: u8,
    },
}

impl Simd {
    /// The general registers it writes.
    pub fn gp_dests(&self) -> Vec<Reg> {
        match *self {
            Simd::Load { addr: Addr::Imm { base, mode: IdxMode::Pre | IdxMode::Post, .. }, .. }
            | Simd::Store { addr: Addr::Imm { base, mode: IdxMode::Pre | IdxMode::Post, .. }, .. } => vec![base],
            Simd::Pair { base, mode: IdxMode::Pre | IdxMode::Post, .. } => vec![base],
            Simd::Multi { rn, post: Post::Imm | Post::Reg(_), .. }
            | Simd::Single { rn, post: Post::Imm | Post::Reg(_), .. } => vec![rn],
            Simd::FpToInt { rd, .. } | Simd::Mov { rd, .. } => vec![rd],
            Simd::FMovGp { to_gp: true, gp, .. } => vec![gp],
            _ => vec![],
        }
    }

    pub fn writes_flags(&self) -> bool {
        matches!(self, Simd::FCmp { .. } | Simd::FCcmp { .. })
    }

    pub fn writes_memory(&self) -> bool {
        matches!(
            self,
            Simd::Store { .. }
                | Simd::Pair { load: false, .. }
                | Simd::Multi { load: false, .. }
                | Simd::Single { load: false, .. }
        )
    }
}

fn bits(w: u32, hi: u32, lo: u32) -> u32 {
    (w >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

fn bit(w: u32, i: u32) -> bool {
    (w >> i) & 1 == 1
}

fn sext(v: u64, n: u32) -> i64 {
    ((v << (64 - n)) as i64) >> (64 - n)
}

fn xr(n: u32) -> Reg {
    if n == 31 { Reg::Zr } else { Reg::X(n as u8) }
}

fn sp(n: u32) -> Reg {
    if n == 31 { Reg::Sp } else { Reg::X(n as u8) }
}

fn s(k: Simd) -> Kind {
    Kind::Simd(k)
}

/// The FP element size of an ftype field (00 S, 01 D, 11 H).
fn ftype(w: u32) -> Option<u8> {
    match bits(w, 23, 22) {
        0 => Some(2),
        1 => Some(3),
        3 => Some(1),
        _ => None,
    }
}

/// VFPExpandImm: the 8-bit FP immediate as a value of `es` (2 = S, 3 = D).
pub fn fp_imm(imm8: u32, es: u8) -> u64 {
    let sign = (imm8 >> 7) as u64;
    let b6 = (imm8 >> 6) & 1;
    let low = (imm8 & 0x3f) as u64;
    if es == 2 {
        let exp = ((b6 ^ 1) << 7 | if b6 == 1 { 0x7c } else { 0 } | (imm8 >> 4) & 3) as u64;
        sign << 31 | exp << 23 | (low & 0xf) << 19
    } else {
        let exp = ((b6 ^ 1) << 10 | if b6 == 1 { 0x3fc } else { 0 } | (imm8 >> 4) & 3) as u64;
        sign << 63 | exp << 52 | (low & 0xf) << 48
    }
}

/// Data processing, scalar FP and Advanced SIMD (bits 28:25 = x111).
pub fn decode_dp(w: u32) -> Kind {
    if let Some(k) = crypto(w) {
        return k;
    }
    if w & 0x5e00_0000 == 0x1e00_0000 {
        return fp(w);
    }
    if w & 0x9f20_0400 == 0x0e20_0400 {
        return three_same(w, false);
    }
    if w & 0xdf20_0400 == 0x5e20_0400 {
        return three_same(w, true);
    }
    if w & 0x9f20_0c00 == 0x0e20_0000 {
        return three_diff(w);
    }
    if w & 0x9f3e_0c00 == 0x0e20_0800 {
        return two_misc(w, false);
    }
    if w & 0xdf3e_0c00 == 0x5e20_0800 {
        return two_misc(w, true);
    }
    if w & 0x9f3e_0c00 == 0x0e30_0800 {
        return across(w);
    }
    if w & 0xdf3e_0c00 == 0x5e30_0800 {
        return scalar_pairwise(w);
    }
    if w & 0x9fe0_8400 == 0x0e00_0400 {
        return copy(w);
    }
    if w & 0xffe0_fc00 == 0x5e00_0400 {
        let imm5 = bits(w, 20, 16);
        let es = imm5.trailing_zeros();
        if es > 3 {
            return Kind::Unknown;
        }
        let idx = (imm5 >> (es + 1)) as u8;
        return s(Simd::DupElem { sh: Shape::scalar(es), rd: bits(w, 4, 0) as u8, rn: bits(w, 9, 5) as u8, idx });
    }
    if w & 0xbf20_8c00 == 0x0e00_0800 {
        let op = match bits(w, 14, 12) {
            1 => Perm::Uzp1,
            2 => Perm::Trn1,
            3 => Perm::Zip1,
            5 => Perm::Uzp2,
            6 => Perm::Trn2,
            7 => Perm::Zip2,
            _ => return Kind::Unknown,
        };
        let (q, es) = (bit(w, 30), bits(w, 23, 22));
        if es == 3 && !q {
            return Kind::Unknown;
        }
        return s(Simd::Perm {
            q,
            es: es as u8,
            op,
            rd: bits(w, 4, 0) as u8,
            rn: bits(w, 9, 5) as u8,
            rm: bits(w, 20, 16) as u8,
        });
    }
    if w & 0xbf20_8400 == 0x2e00_0000 {
        let (q, idx) = (bit(w, 30), bits(w, 14, 11));
        if bits(w, 23, 22) != 0 || (!q && idx > 7) {
            return Kind::Unknown;
        }
        return s(Simd::Ext {
            q,
            rd: bits(w, 4, 0) as u8,
            rn: bits(w, 9, 5) as u8,
            rm: bits(w, 20, 16) as u8,
            idx: idx as u8,
        });
    }
    if w & 0xbf20_8c00 == 0x0e00_0000 {
        if bits(w, 23, 22) != 0 {
            return Kind::Unknown;
        }
        return s(Simd::Tbl {
            q: bit(w, 30),
            tbx: bit(w, 12),
            len: bits(w, 14, 13) as u8 + 1,
            rd: bits(w, 4, 0) as u8,
            rn: bits(w, 9, 5) as u8,
            rm: bits(w, 20, 16) as u8,
        });
    }
    if w & 0x9ff8_0400 == 0x0f00_0400 {
        return mod_imm(w);
    }
    if w & 0x9f80_0400 == 0x0f00_0400 {
        return shift_imm(w, false);
    }
    if w & 0xdf80_0400 == 0x5f00_0400 {
        return shift_imm(w, true);
    }
    if w & 0x9f00_0400 == 0x0f00_0000 {
        return indexed(w, false);
    }
    if w & 0xdf00_0400 == 0x5f00_0000 {
        return indexed(w, true);
    }
    Kind::Unknown
}

fn fp(w: u32) -> Kind {
    let (rd, rn, rm) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8, bits(w, 20, 16) as u8);
    if bit(w, 29) {
        return Kind::Unknown;
    }
    // FP data processing, three sources.
    if w & 0x5f00_0000 == 0x1f00_0000 {
        let Some(es) = ftype(w) else { return Kind::Unknown };
        if bit(w, 31) || es == 1 {
            return Kind::Unknown;
        }
        let (o1, o0) = (bit(w, 21), bit(w, 15));
        let (neg_prod, neg_acc) = (o1 != o0, o1);
        return s(Simd::F3 { es, neg_prod, neg_acc, rd, rn, rm, ra: bits(w, 14, 10) as u8 });
    }
    // Conversions between FP and fixed point / integers.
    if !bit(w, 21) {
        if w & 0x7f20_0000 != 0x1e00_0000 {
            return Kind::Unknown;
        }
        let sf = bit(w, 31);
        let Some(es) = ftype(w) else { return Kind::Unknown };
        let scale = bits(w, 15, 10);
        if es == 1 || (!sf && scale < 32) {
            return Kind::Unknown;
        }
        let fbits = (64 - scale) as u8;
        return match (bits(w, 20, 19), bits(w, 18, 16)) {
            (0, 2) => s(Simd::IntToFp { sf, es, signed: true, fbits, rd, rn: xr(rn as u32) }),
            (0, 3) => s(Simd::IntToFp { sf, es, signed: false, fbits, rd, rn: xr(rn as u32) }),
            (3, 0) => s(Simd::FpToInt { sf, es, signed: true, rnd: Rnd::Zero, fbits, rd: xr(rd as u32), rn }),
            (3, 1) => s(Simd::FpToInt { sf, es, signed: false, rnd: Rnd::Zero, fbits, rd: xr(rd as u32), rn }),
            _ => Kind::Unknown,
        };
    }
    if bits(w, 15, 10) == 0 {
        let sf = bit(w, 31);
        let (rmode, opcode) = (bits(w, 20, 19), bits(w, 18, 16));
        let ft = bits(w, 23, 22);
        if opcode >= 6 {
            // FMOV between general and FP registers.
            let to_gp = opcode == 6;
            return match (sf, ft, rmode) {
                (false, 0, 0) => s(Simd::FMovGp {
                    to_gp,
                    sf,
                    top: false,
                    gp: xr(if to_gp { rd } else { rn } as u32),
                    v: if to_gp { rn } else { rd },
                }),
                (true, 1, 0) => s(Simd::FMovGp {
                    to_gp,
                    sf,
                    top: false,
                    gp: xr(if to_gp { rd } else { rn } as u32),
                    v: if to_gp { rn } else { rd },
                }),
                (true, 2, 1) => s(Simd::FMovGp {
                    to_gp,
                    sf,
                    top: true,
                    gp: xr(if to_gp { rd } else { rn } as u32),
                    v: if to_gp { rn } else { rd },
                }),
                _ => Kind::Unknown,
            };
        }
        let Some(es) = ftype(w) else { return Kind::Unknown };
        if es == 1 {
            return Kind::Unknown;
        }
        return match (rmode, opcode) {
            (0, 2) | (0, 3) => s(Simd::IntToFp { sf, es, signed: opcode == 2, fbits: 0, rd, rn: xr(rn as u32) }),
            (_, 0) | (_, 1) | (0, 4) | (0, 5) => {
                let rnd = match (rmode, opcode) {
                    (0, 4) | (0, 5) => Rnd::Away,
                    (0, _) => Rnd::Even,
                    (1, _) => Rnd::Up,
                    (2, _) => Rnd::Down,
                    _ => Rnd::Zero,
                };
                s(Simd::FpToInt { sf, es, signed: opcode & 1 == 0, rnd, fbits: 0, rd: xr(rd as u32), rn })
            }
            _ => Kind::Unknown,
        };
    }
    if bit(w, 31) {
        return Kind::Unknown;
    }
    let Some(es) = ftype(w) else { return Kind::Unknown };
    if bits(w, 14, 10) == 0b10000 {
        let op = match bits(w, 20, 15) {
            0 => F1::Mov,
            1 => F1::Abs,
            2 => F1::Neg,
            3 => F1::Sqrt,
            4 => F1::Cvt(2),
            5 => F1::Cvt(3),
            7 => F1::Cvt(1),
            8 => F1::Rint(Rnd::Even),
            9 => F1::Rint(Rnd::Up),
            10 => F1::Rint(Rnd::Down),
            11 => F1::Rint(Rnd::Zero),
            12 => F1::Rint(Rnd::Away),
            14 | 15 => F1::Rint(Rnd::Even),
            _ => return Kind::Unknown,
        };
        let ok = match op {
            F1::Cvt(to) => to != es,
            _ => es != 1,
        };
        return if ok { s(Simd::F1 { es, op, rd, rn }) } else { Kind::Unknown };
    }
    if es == 1 {
        return Kind::Unknown;
    }
    if bits(w, 13, 10) == 0b1000 {
        if bits(w, 15, 14) != 0 || bits(w, 2, 0) != 0 {
            return Kind::Unknown;
        }
        let zero = bit(w, 3);
        if zero && rm != 0 {
            return Kind::Unknown;
        }
        return s(Simd::FCmp { es, rn, rm: if zero { None } else { Some(rm) } });
    }
    if bits(w, 12, 10) == 0b100 {
        if bits(w, 9, 5) != 0 {
            return Kind::Unknown;
        }
        return s(Simd::FImm { es, rd, bits: fp_imm(bits(w, 20, 13), es) });
    }
    let cond = bits(w, 15, 12);
    match bits(w, 11, 10) {
        1 => s(Simd::FCcmp { es, rn, rm, nzcv: bits(w, 3, 0), cond }),
        2 => {
            let op = match bits(w, 15, 12) {
                0 => F2::Mul,
                1 => F2::Div,
                2 => F2::Add,
                3 => F2::Sub,
                4 => F2::Max,
                5 => F2::Min,
                6 => F2::MaxNm,
                7 => F2::MinNm,
                8 => F2::NMul,
                _ => return Kind::Unknown,
            };
            s(Simd::F2 { es, op, rd, rn, rm })
        }
        3 => s(Simd::FCsel { es, rd, rn, rm, cond }),
        _ => Kind::Unknown,
    }
}

fn three_same(w: u32, scalar: bool) -> Kind {
    let (q, u, size) = (bit(w, 30), bit(w, 29), bits(w, 23, 22));
    let (rd, rn, rm) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8, bits(w, 20, 16) as u8);
    let opcode = bits(w, 15, 11);
    let fp_sz = 2 + (size & 1);
    let (op, es) = if opcode >= 0b11000 {
        let hi = size >> 1 == 1;
        let op = match (opcode, u, hi) {
            (0b11000, false, false) => V3::Fmaxnm,
            (0b11000, false, true) => V3::Fminnm,
            (0b11000, true, false) => V3::Fmaxnmp,
            (0b11000, true, true) => V3::Fminnmp,
            (0b11001, false, false) => V3::Fmla,
            (0b11001, false, true) => V3::Fmls,
            (0b11010, false, false) => V3::Fadd,
            (0b11010, false, true) => V3::Fsub,
            (0b11010, true, false) => V3::Faddp,
            (0b11010, true, true) => V3::Fabd,
            (0b11011, false, false) => V3::Fmulx,
            (0b11011, true, false) => V3::Fmul,
            (0b11100, false, false) => V3::Fcmeq,
            (0b11100, true, false) => V3::Fcmge,
            (0b11100, true, true) => V3::Fcmgt,
            (0b11101, true, false) => V3::Facge,
            (0b11101, true, true) => V3::Facgt,
            (0b11110, false, false) => V3::Fmax,
            (0b11110, false, true) => V3::Fmin,
            (0b11110, true, false) => V3::Fmaxp,
            (0b11110, true, true) => V3::Fminp,
            (0b11111, false, false) => V3::Frecps,
            (0b11111, false, true) => V3::Frsqrts,
            (0b11111, true, false) => V3::Fdiv,
            _ => return Kind::Unknown,
        };
        if !scalar && fp_sz == 3 && !q {
            return Kind::Unknown;
        }
        let scalar_ok = matches!(
            op,
            V3::Fmulx | V3::Fcmeq | V3::Fcmge | V3::Fcmgt | V3::Facge | V3::Facgt | V3::Fabd | V3::Frecps | V3::Frsqrts
        );
        if scalar && !scalar_ok {
            return Kind::Unknown;
        }
        (op, fp_sz)
    } else {
        let op = match (opcode, u) {
            (0b00000, false) => V3::Shadd,
            (0b00000, true) => V3::Uhadd,
            (0b00001, false) => V3::Sqadd,
            (0b00001, true) => V3::Uqadd,
            (0b00010, false) => V3::Srhadd,
            (0b00010, true) => V3::Urhadd,
            (0b00011, false) => [V3::And, V3::Bic, V3::Orr, V3::Orn][size as usize],
            (0b00011, true) => [V3::Eor, V3::Bsl, V3::Bit, V3::Bif][size as usize],
            (0b00100, false) => V3::Shsub,
            (0b00100, true) => V3::Uhsub,
            (0b00101, false) => V3::Sqsub,
            (0b00101, true) => V3::Uqsub,
            (0b00110, false) => V3::Cmgt,
            (0b00110, true) => V3::Cmhi,
            (0b00111, false) => V3::Cmge,
            (0b00111, true) => V3::Cmhs,
            (0b01000, false) => V3::Sshl,
            (0b01000, true) => V3::Ushl,
            (0b01010, false) => V3::Srshl,
            (0b01010, true) => V3::Urshl,
            (0b01001, false) => V3::Sqshl,
            (0b01001, true) => V3::Uqshl,
            (0b01011, false) => V3::Sqrshl,
            (0b01011, true) => V3::Uqrshl,
            (0b01100, false) => V3::Smax,
            (0b01100, true) => V3::Umax,
            (0b01101, false) => V3::Smin,
            (0b01101, true) => V3::Umin,
            (0b01110, false) => V3::Sabd,
            (0b01110, true) => V3::Uabd,
            (0b01111, false) => V3::Saba,
            (0b01111, true) => V3::Uaba,
            (0b10000, false) => V3::Add,
            (0b10000, true) => V3::Sub,
            (0b10001, false) => V3::Cmtst,
            (0b10001, true) => V3::Cmeq,
            (0b10010, false) => V3::Mla,
            (0b10010, true) => V3::Mls,
            (0b10011, false) => V3::Mul,
            (0b10100, false) => V3::Smaxp,
            (0b10100, true) => V3::Umaxp,
            (0b10101, false) => V3::Sminp,
            (0b10101, true) => V3::Uminp,
            (0b10110, false) => V3::Sqdmulh,
            (0b10110, true) => V3::Sqrdmulh,
            (0b10111, false) => V3::Addp,
            (0b10011, true) if size == 0 => V3::Pmul,
            _ => return Kind::Unknown,
        };
        let logic = opcode == 0b00011;
        let es = if logic { 0 } else { size };
        if !scalar && !logic && size == 3 && !q {
            return Kind::Unknown;
        }
        let no_d = matches!(
            op,
            V3::Mul
                | V3::Mla
                | V3::Mls
                | V3::Smax
                | V3::Smin
                | V3::Umax
                | V3::Umin
                | V3::Sabd
                | V3::Uabd
                | V3::Saba
                | V3::Uaba
                | V3::Shadd
                | V3::Uhadd
                | V3::Srhadd
                | V3::Urhadd
                | V3::Shsub
                | V3::Uhsub
                | V3::Smaxp
                | V3::Sminp
                | V3::Umaxp
                | V3::Uminp
        );
        if !scalar && no_d && size == 3 {
            return Kind::Unknown;
        }
        if matches!(op, V3::Sqdmulh | V3::Sqrdmulh) && (size == 0 || size == 3) {
            return Kind::Unknown;
        }
        if scalar {
            let ok = match op {
                V3::Sqadd | V3::Uqadd | V3::Sqsub | V3::Uqsub => true,
                V3::Sqshl | V3::Uqshl | V3::Sqrshl | V3::Uqrshl => true,
                V3::Sqdmulh | V3::Sqrdmulh => true,
                V3::Add
                | V3::Sub
                | V3::Cmeq
                | V3::Cmgt
                | V3::Cmge
                | V3::Cmhi
                | V3::Cmhs
                | V3::Cmtst
                | V3::Sshl
                | V3::Ushl
                | V3::Srshl
                | V3::Urshl => size == 3,
                _ => false,
            };
            if !ok {
                return Kind::Unknown;
            }
        }
        (op, es)
    };
    let sh = if scalar { Shape::scalar(es) } else { Shape::vec(q, es) };
    s(Simd::V3 { sh, op, rd, rn, rm })
}

fn crypto(w: u32) -> Option<Kind> {
    use crate::helpers::*;
    let (rd, rn, rm) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8, bits(w, 20, 16) as u8);
    let id = if w & 0xffff_0c00 == 0x4e28_0800 {
        match bits(w, 16, 12) {
            0b00100 => AESE,
            0b00101 => AESD,
            0b00110 => AESMC,
            0b00111 => AESIMC,
            _ => return Some(Kind::Unknown),
        }
    } else if w & 0xffe0_8c00 == 0x5e00_0000 {
        match bits(w, 14, 12) {
            0 => SHA1C,
            1 => SHA1P,
            2 => SHA1M,
            3 => SHA1SU0,
            4 => SHA256H,
            5 => SHA256H2,
            6 => SHA256SU1,
            _ => return Some(Kind::Unknown),
        }
    } else if w & 0xffff_0c00 == 0x5e28_0800 {
        match bits(w, 16, 12) {
            0 => SHA1H,
            1 => SHA1SU1,
            2 => SHA256SU0,
            _ => return Some(Kind::Unknown),
        }
    } else {
        return None;
    };
    Some(s(Simd::Crypto { id, rd, rn, rm }))
}

fn three_diff(w: u32) -> Kind {
    let (q, u, size) = (bit(w, 30), bit(w, 29), bits(w, 23, 22));
    if bits(w, 15, 12) == 14 && !u && (size == 0 || size == 3) {
        let (rd, rn, rm) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8, bits(w, 20, 16) as u8);
        return s(Simd::VD { q, es: size as u8, op: VD::Pmull, rd, rn, rm });
    }
    if size == 3 {
        return Kind::Unknown;
    }
    let op = match (bits(w, 15, 12), u) {
        (0, false) => VD::Saddl,
        (0, true) => VD::Uaddl,
        (1, false) => VD::Saddw,
        (1, true) => VD::Uaddw,
        (2, false) => VD::Ssubl,
        (2, true) => VD::Usubl,
        (3, false) => VD::Ssubw,
        (3, true) => VD::Usubw,
        (4, false) => VD::Addhn,
        (4, true) => VD::Raddhn,
        (5, false) => VD::Sabal,
        (5, true) => VD::Uabal,
        (6, false) => VD::Subhn,
        (6, true) => VD::Rsubhn,
        (7, false) => VD::Sabdl,
        (7, true) => VD::Uabdl,
        (8, false) => VD::Smlal,
        (8, true) => VD::Umlal,
        (9, false) if size != 0 => VD::Sqdmlal,
        (10, false) => VD::Smlsl,
        (10, true) => VD::Umlsl,
        (11, false) if size != 0 => VD::Sqdmlsl,
        (12, false) => VD::Smull,
        (12, true) => VD::Umull,
        (13, false) if size != 0 => VD::Sqdmull,
        _ => return Kind::Unknown,
    };
    s(Simd::VD { q, es: size as u8, op, rd: bits(w, 4, 0) as u8, rn: bits(w, 9, 5) as u8, rm: bits(w, 20, 16) as u8 })
}

fn two_misc(w: u32, scalar: bool) -> Kind {
    let (q, u, size) = (bit(w, 30), bit(w, 29), bits(w, 23, 22));
    let (rd, rn) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8);
    let opcode = bits(w, 16, 12);
    let hi = size >> 1 == 1;
    let fsz = 2 + (size & 1);
    let fp_op = |op: V2| (op, fsz);
    let (op, es) = match (opcode, u) {
        (0b00000, false) => (V2::Rev64, size),
        (0b00000, true) => (V2::Rev32, size),
        (0b00001, false) => (V2::Rev16, size),
        (0b00010, false) => (V2::Saddlp, size),
        (0b00010, true) => (V2::Uaddlp, size),
        (0b00100, false) => (V2::Cls, size),
        (0b00100, true) => (V2::Clz, size),
        (0b00101, false) if size == 0 => (V2::Cnt, 0),
        (0b00101, true) if size == 0 => (V2::Not, 0),
        (0b00101, true) if size == 1 => (V2::Rbit, 0),
        (0b00110, false) => (V2::Sadalp, size),
        (0b00110, true) => (V2::Uadalp, size),
        (0b00111, false) => (V2::Sqabs, size),
        (0b00111, true) => (V2::Sqneg, size),
        (0b01000, false) => (V2::Cmgt0, size),
        (0b01000, true) => (V2::Cmge0, size),
        (0b01001, false) => (V2::Cmeq0, size),
        (0b01001, true) => (V2::Cmle0, size),
        (0b01010, false) => (V2::Cmlt0, size),
        (0b01011, false) => (V2::Abs, size),
        (0b01011, true) => (V2::Neg, size),
        (0b10010, false) => (V2::Xtn, size),
        (0b10010, true) => (V2::Sqxtun, size),
        (0b10011, true) => (V2::Shll, size),
        (0b10100, false) => (V2::Sqxtn, size),
        (0b10100, true) => (V2::Uqxtn, size),
        // es is the narrow (destination) size: H from S, S from D.
        (0b10110, false) if !hi => (V2::Fcvtn, 1 + (size & 1)),
        (0b10111, false) if !hi => (V2::Fcvtl, 1 + (size & 1)),
        (0b11000, false) => fp_op(V2::Frint(if hi { Rnd::Up } else { Rnd::Even })),
        (0b11000, true) if !hi => fp_op(V2::Frint(Rnd::Away)),
        (0b11001, false) => fp_op(V2::Frint(if hi { Rnd::Zero } else { Rnd::Down })),
        (0b11001, true) => fp_op(V2::Frint(Rnd::Even)),
        (0b11010, false) => fp_op(V2::FcvtS(if hi { Rnd::Up } else { Rnd::Even })),
        (0b11010, true) => fp_op(V2::FcvtU(if hi { Rnd::Up } else { Rnd::Even })),
        (0b11011, false) => fp_op(V2::FcvtS(if hi { Rnd::Zero } else { Rnd::Down })),
        (0b11011, true) => fp_op(V2::FcvtU(if hi { Rnd::Zero } else { Rnd::Down })),
        (0b11100, false) if !hi => fp_op(V2::FcvtS(Rnd::Away)),
        (0b11100, true) if !hi => fp_op(V2::FcvtU(Rnd::Away)),
        (0b11101, false) if !hi => fp_op(V2::Scvtf),
        (0b11101, true) if !hi => fp_op(V2::Ucvtf),
        (0b11101, false) => fp_op(V2::Frecpe),
        (0b11101, true) => fp_op(V2::Frsqrte),
        (0b01100, false) if hi => fp_op(V2::Fcmgt0),
        (0b01100, true) if hi => fp_op(V2::Fcmge0),
        (0b01101, false) if hi => fp_op(V2::Fcmeq0),
        (0b01101, true) if hi => fp_op(V2::Fcmle0),
        (0b01110, false) if hi => fp_op(V2::Fcmlt0),
        (0b01111, false) if hi => fp_op(V2::Fabs),
        (0b01111, true) if hi => fp_op(V2::Fneg),
        (0b11111, true) if hi => fp_op(V2::Fsqrt),
        _ => return Kind::Unknown,
    };
    let fp = matches!(
        op,
        V2::Frint(_)
            | V2::FcvtS(_)
            | V2::FcvtU(_)
            | V2::Scvtf
            | V2::Ucvtf
            | V2::Frecpe
            | V2::Frsqrte
            | V2::Fcmgt0
            | V2::Fcmge0
            | V2::Fcmeq0
            | V2::Fcmle0
            | V2::Fcmlt0
            | V2::Fabs
            | V2::Fneg
            | V2::Fsqrt
    );
    let narrow = matches!(op, V2::Xtn | V2::Sqxtn | V2::Uqxtn | V2::Sqxtun | V2::Fcvtn | V2::Fcvtl | V2::Shll);
    let ok = if scalar {
        match op {
            V2::Cmgt0 | V2::Cmge0 | V2::Cmeq0 | V2::Cmle0 | V2::Cmlt0 | V2::Abs | V2::Neg => es == 3,
            V2::Sqabs | V2::Sqneg => true,
            V2::Sqxtn | V2::Uqxtn | V2::Sqxtun => es < 3,
            V2::Frint(_) | V2::Fabs | V2::Fneg | V2::Fsqrt => false,
            _ => fp,
        }
    } else if fp {
        es != 3 || q
    } else if narrow {
        es < 3
    } else {
        match op {
            V2::Rev64 => es < 3,
            V2::Rev32 => es < 2,
            V2::Rev16 => es == 0,
            V2::Saddlp | V2::Uaddlp | V2::Sadalp | V2::Uadalp | V2::Cls | V2::Clz => es < 3,
            _ => es != 3 || q,
        }
    };
    if !ok {
        return Kind::Unknown;
    }
    let sh = if scalar { Shape::scalar(es) } else { Shape::vec(q, es) };
    s(Simd::V2 { sh, op, rd, rn })
}

fn across(w: u32) -> Kind {
    let (q, u, size) = (bit(w, 30), bit(w, 29), bits(w, 23, 22));
    let op = match (bits(w, 16, 12), u) {
        (0b00011, false) => Across::Saddlv,
        (0b00011, true) => Across::Uaddlv,
        (0b01010, false) => Across::Smaxv,
        (0b01010, true) => Across::Umaxv,
        (0b11010, false) => Across::Sminv,
        (0b11010, true) => Across::Uminv,
        (0b11011, false) => Across::Addv,
        (0b01100, true) if q && size & 1 == 0 => {
            if size == 0 {
                Across::Fmaxnmv
            } else {
                Across::Fminnmv
            }
        }
        (0b01111, true) if q && size & 1 == 0 => {
            if size == 0 {
                Across::Fmaxv
            } else {
                Across::Fminv
            }
        }
        _ => return Kind::Unknown,
    };
    let fp = matches!(op, Across::Fmaxv | Across::Fminv | Across::Fmaxnmv | Across::Fminnmv);
    let es = if fp { 2 } else { size };
    if !fp && (es == 3 || (es == 2 && !q)) {
        return Kind::Unknown;
    }
    s(Simd::Across { q, es: es as u8, op, rd: bits(w, 4, 0) as u8, rn: bits(w, 9, 5) as u8 })
}

fn scalar_pairwise(w: u32) -> Kind {
    let (u, size) = (bit(w, 29), bits(w, 23, 22));
    let (rd, rn) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8);
    let fsz = 2 + (size & 1);
    let (op, es) = match (bits(w, 16, 12), u, size >> 1) {
        (0b11011, false, _) if size == 3 => (Across::Addp, 3),
        (0b01100, true, 0) => (Across::Fmaxnmv, fsz),
        (0b01100, true, 1) => (Across::Fminnmv, fsz),
        (0b01101, true, 0) => (Across::Faddp, fsz),
        (0b01111, true, 0) => (Across::Fmaxv, fsz),
        (0b01111, true, 1) => (Across::Fminv, fsz),
        _ => return Kind::Unknown,
    };
    // Two lanes: 2S is a 64-bit vector, 2D a 128-bit one.
    s(Simd::Across { q: es == 3, es: es as u8, op, rd, rn })
}

fn copy(w: u32) -> Kind {
    let (q, op) = (bit(w, 30), bit(w, 29));
    let (rd, rn) = (bits(w, 4, 0) as u8, bits(w, 9, 5));
    let (imm5, imm4) = (bits(w, 20, 16), bits(w, 14, 11));
    let es = imm5.trailing_zeros();
    if es > 3 {
        return Kind::Unknown;
    }
    let idx = (imm5 >> (es + 1)) as u8;
    if op {
        if !q {
            return Kind::Unknown;
        }
        return s(Simd::InsElem { es: es as u8, rd, idx, rn: rn as u8, idx2: (imm4 >> es) as u8 });
    }
    match imm4 {
        0 if (es != 3 || q) => s(Simd::DupElem { sh: Shape::vec(q, es), rd, rn: rn as u8, idx }),
        1 if (es != 3 || q) => s(Simd::DupGp { q, es: es as u8, rd, rn: xr(rn) }),
        3 if q => s(Simd::InsGp { es: es as u8, rd, idx, rn: xr(rn) }),
        5 if es < 2 || (es == 2 && q) => {
            s(Simd::Mov { es: es as u8, signed: true, to64: q, rd: xr(rd as u32), rn: rn as u8, idx })
        }
        7 if (es == 3) == q => {
            s(Simd::Mov { es: es as u8, signed: false, to64: q, rd: xr(rd as u32), rn: rn as u8, idx })
        }
        _ => Kind::Unknown,
    }
}

fn mod_imm(w: u32) -> Kind {
    let (q, op) = (bit(w, 30), bit(w, 29));
    let cmode = bits(w, 15, 12);
    let rd = bits(w, 4, 0) as u8;
    if bit(w, 11) {
        return Kind::Unknown;
    }
    let imm8 = (bits(w, 18, 16) << 5 | bits(w, 9, 5)) as u64;
    let (es, kind, imm) = match cmode {
        0..=7 if cmode & 1 == 0 => (2, 0, imm8 << (8 * (cmode >> 1))),
        0..=7 => (2, 1, imm8 << (8 * (cmode >> 1))),
        8 | 10 => (1, 0, imm8 << (8 * ((cmode >> 1) & 1))),
        9 | 11 => (1, 1, imm8 << (8 * ((cmode >> 1) & 1))),
        12 => (2, 0, imm8 << 8 | 0xff),
        13 => (2, 0, imm8 << 16 | 0xffff),
        14 if !op => (0, 0, imm8),
        14 => {
            let mut v = 0u64;
            for i in 0..8 {
                if imm8 >> i & 1 == 1 {
                    v |= 0xff << (8 * i);
                }
            }
            (3, 0, v)
        }
        15 if !op => (2, 0, fp_imm(imm8 as u32, 2)),
        15 if q => (3, 0, fp_imm(imm8 as u32, 3)),
        _ => return Kind::Unknown,
    };
    // MVNI / BIC take the inverted immediate (the 64-bit and FP forms have op = 1 as MOVI / FMOV).
    let (opk, imm) = match (kind, op, cmode) {
        (_, true, 14 | 15) => (0, imm),
        (0, true, _) => (0, !imm & ((1u64 << (8 << es)) - 1)),
        (0, false, _) => (0, imm),
        (_, false, _) => (1, imm),
        (_, true, _) => (2, imm),
    };
    s(Simd::VImm { q, es, op: opk, imm, rd })
}

fn shift_imm(w: u32, scalar: bool) -> Kind {
    let (q, u) = (bit(w, 30), bit(w, 29));
    let (rd, rn) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8);
    let immh = bits(w, 22, 19);
    let immhb = bits(w, 22, 16);
    if immh == 0 {
        return Kind::Unknown;
    }
    let es = 31 - immh.leading_zeros();
    let esize = 8u32 << es;
    let right = 2 * esize - immhb;
    let left = immhb - esize;
    let (op, shift) = match (bits(w, 15, 11), u) {
        (0b00000, false) => (Sh::Sshr, right),
        (0b00000, true) => (Sh::Ushr, right),
        (0b00010, false) => (Sh::Ssra, right),
        (0b00010, true) => (Sh::Usra, right),
        (0b00100, false) => (Sh::Srshr, right),
        (0b00100, true) => (Sh::Urshr, right),
        (0b00110, false) => (Sh::Srsra, right),
        (0b00110, true) => (Sh::Ursra, right),
        (0b01000, true) => (Sh::Sri, right),
        (0b01010, false) => (Sh::Shl, left),
        (0b01010, true) => (Sh::Sli, left),
        (0b01100, true) => (Sh::Sqshlu, left),
        (0b01110, false) => (Sh::Sqshl, left),
        (0b01110, true) => (Sh::Uqshl, left),
        (0b10000, false) => (Sh::Shrn, right),
        (0b10000, true) => (Sh::Sqshrun, right),
        (0b10001, false) => (Sh::Rshrn, right),
        (0b10001, true) => (Sh::Sqrshrun, right),
        (0b10010, false) => (Sh::Sqshrn, right),
        (0b10010, true) => (Sh::Uqshrn, right),
        (0b10011, false) => (Sh::Sqrshrn, right),
        (0b10011, true) => (Sh::Uqrshrn, right),
        (0b10100, false) => (Sh::Sshll, left),
        (0b10100, true) => (Sh::Ushll, left),
        (0b11100, false) => (Sh::Scvtf, right),
        (0b11100, true) => (Sh::Ucvtf, right),
        (0b11111, false) => (Sh::Fcvtzs, right),
        (0b11111, true) => (Sh::Fcvtzu, right),
        _ => return Kind::Unknown,
    };
    let narrow = matches!(
        op,
        Sh::Shrn | Sh::Rshrn | Sh::Sqshrn | Sh::Uqshrn | Sh::Sqrshrn | Sh::Uqrshrn | Sh::Sqshrun | Sh::Sqrshrun
    );
    let long = matches!(op, Sh::Sshll | Sh::Ushll);
    let fp = matches!(op, Sh::Scvtf | Sh::Ucvtf | Sh::Fcvtzs | Sh::Fcvtzu);
    if (narrow || long) && es == 3 {
        return Kind::Unknown;
    }
    if fp && es < 2 {
        return Kind::Unknown;
    }
    if scalar {
        let ok = match op {
            Sh::Shrn | Sh::Rshrn | Sh::Sshll | Sh::Ushll => false,
            _ if narrow || fp => true,
            Sh::Sqshl | Sh::Uqshl | Sh::Sqshlu => true,
            _ => es == 3,
        };
        if !ok {
            return Kind::Unknown;
        }
    } else if !narrow && !long && es == 3 && !q {
        return Kind::Unknown;
    }
    let sh = if scalar { Shape::scalar(es) } else { Shape::vec(q, es) };
    s(Simd::Shift { sh, op, shift: shift as u8, rd, rn })
}

fn indexed(w: u32, scalar: bool) -> Kind {
    let (q, u, size) = (bit(w, 30), bit(w, 29), bits(w, 23, 22));
    let (rd, rn) = (bits(w, 4, 0) as u8, bits(w, 9, 5) as u8);
    let (l, m, h) = (bits(w, 21, 21), bits(w, 20, 20), bits(w, 11, 11));
    let op = match (bits(w, 15, 12), u) {
        (0b0000, true) => VI::Mla,
        (0b0100, true) => VI::Mls,
        (0b1000, false) => VI::Mul,
        (0b0010, false) => VI::Smlal,
        (0b0010, true) => VI::Umlal,
        (0b0110, false) => VI::Smlsl,
        (0b0110, true) => VI::Umlsl,
        (0b1010, false) => VI::Smull,
        (0b1010, true) => VI::Umull,
        (0b1100, false) => VI::Sqdmulh,
        (0b1101, false) => VI::Sqrdmulh,
        (0b0011, false) => VI::Sqdmlal,
        (0b0111, false) => VI::Sqdmlsl,
        (0b1011, false) => VI::Sqdmull,
        (0b1101, true) => VI::Sqrdmlah,
        (0b1111, true) => VI::Sqrdmlsh,
        (0b0001, false) => VI::Fmla,
        (0b0101, false) => VI::Fmls,
        (0b1001, false) => VI::Fmul,
        (0b1001, true) => VI::Fmulx,
        _ => return Kind::Unknown,
    };
    let fp = matches!(op, VI::Fmul | VI::Fmla | VI::Fmls | VI::Fmulx);
    let (es, idx, rm) = if fp {
        match size {
            2 => (2, h << 1 | l, m << 4 | bits(w, 19, 16)),
            3 if l == 0 && (q || scalar) => (3, h, m << 4 | bits(w, 19, 16)),
            _ => return Kind::Unknown,
        }
    } else {
        match size {
            1 => (1, h << 2 | l << 1 | m, bits(w, 19, 16)),
            2 => (2, h << 1 | l, m << 4 | bits(w, 19, 16)),
            _ => return Kind::Unknown,
        }
    };
    let sq = matches!(
        op,
        VI::Sqdmulh | VI::Sqrdmulh | VI::Sqdmull | VI::Sqdmlal | VI::Sqdmlsl | VI::Sqrdmlah | VI::Sqrdmlsh
    );
    if scalar && !fp && !sq {
        return Kind::Unknown;
    }
    let sh = if scalar { Shape::scalar(es) } else { Shape::vec(q, es) };
    s(Simd::Index { sh, op, rd, rn, rm: rm as u8, idx: idx as u8 })
}

/// SIMD&FP register loads and stores (bit 26 set in the load/store group). `size_bits` is 31:30.
pub fn decode_ldst(pc: u64, w: u32) -> Kind {
    let rt = bits(w, 4, 0) as u8;
    let rn = bits(w, 9, 5);
    // Advanced SIMD structures.
    if w & 0xbfbf_0000 == 0x0c00_0000 || w & 0xbfa0_0000 == 0x0c80_0000 {
        let post = if bit(w, 23) {
            let rm = bits(w, 20, 16);
            if rm == 31 { Post::Imm } else { Post::Reg(Reg::X(rm as u8)) }
        } else {
            Post::None
        };
        let (selem, regs) = match bits(w, 15, 12) {
            0b0000 => (4, 4),
            0b0010 => (1, 4),
            0b0100 => (3, 3),
            0b0110 => (1, 3),
            0b0111 => (1, 1),
            0b1000 => (2, 2),
            0b1010 => (1, 2),
            _ => return Kind::Unknown,
        };
        let (q, es) = (bit(w, 30), bits(w, 11, 10));
        if es == 3 && !q && selem > 1 {
            return Kind::Unknown;
        }
        return s(Simd::Multi { load: bit(w, 22), q, es: es as u8, selem, regs, rt, rn: sp(rn), post });
    }
    if w & 0xbf9f_0000 == 0x0d00_0000 || w & 0xbf80_0000 == 0x0d80_0000 {
        let post = if bit(w, 23) {
            let rm = bits(w, 20, 16);
            if rm == 31 { Post::Imm } else { Post::Reg(Reg::X(rm as u8)) }
        } else {
            Post::None
        };
        let load = bit(w, 22);
        let selem = ((bits(w, 15, 13) & 1) << 1 | bits(w, 21, 21)) as u8 + 1;
        let (q, sbit, size) = (bit(w, 30), bits(w, 12, 12), bits(w, 11, 10));
        let qb = q as u32;
        let (es, idx, replicate) = match bits(w, 15, 14) {
            0 => (0, qb << 3 | sbit << 2 | size, false),
            1 if size & 1 == 0 => (1, qb << 2 | sbit << 1 | size >> 1, false),
            2 if size == 0 => (2, qb << 1 | sbit, false),
            2 if size == 1 && sbit == 0 => (3, qb, false),
            3 if load && sbit == 0 => (size, 0, true),
            _ => return Kind::Unknown,
        };
        return s(Simd::Single { load, q, es: es as u8, selem, idx: idx as u8, replicate, rt, rn: sp(rn), post });
    }
    let opc = bits(w, 23, 22);
    let size2 = bits(w, 31, 30);
    if w & 0x3b00_0000 == 0x1800_0000 {
        let size = match size2 {
            0 => 4,
            1 => 8,
            2 => 16,
            _ => return Kind::Unknown,
        };
        let target = (pc as i64).wrapping_add(sext(bits(w, 23, 5) as u64, 19) << 2) as u64;
        return s(Simd::Load { rt, size, addr: Addr::Lit(target) });
    }
    if w & 0x3a00_0000 == 0x2800_0000 {
        let size = match size2 {
            0 => 4,
            1 => 8,
            2 => 16,
            _ => return Kind::Unknown,
        };
        let mode = match bits(w, 24, 23) {
            1 => IdxMode::Post,
            3 => IdxMode::Pre,
            _ => IdxMode::Offset,
        };
        let off = sext(bits(w, 21, 15) as u64, 7) * size as i64;
        return s(Simd::Pair { load: bit(w, 22), size, rt, rt2: bits(w, 14, 10) as u8, base: sp(rn), off, mode });
    }
    // Single register: size:opc<1> gives 1, 2, 4, 8 or 16 bytes; opc<0> is load.
    let size = match (size2, opc >> 1) {
        (0, 1) => 16,
        (_, 1) => return Kind::Unknown,
        (n, _) => 1u32 << n,
    };
    let load = opc & 1 == 1;
    let addr = if w & 0x3b00_0000 == 0x3900_0000 {
        Addr::Imm { base: sp(rn), off: (bits(w, 21, 10) * size) as i64, mode: IdxMode::Offset }
    } else if w & 0x3b20_0000 == 0x3800_0000 {
        let mode = match bits(w, 11, 10) {
            0 => IdxMode::Offset,
            1 => IdxMode::Post,
            3 => IdxMode::Pre,
            _ => return Kind::Unknown,
        };
        Addr::Imm { base: sp(rn), off: sext(bits(w, 20, 12) as u64, 9), mode }
    } else if w & 0x3b20_0c00 == 0x3820_0800 {
        let option = bits(w, 15, 13);
        if option & 2 == 0 {
            return Kind::Unknown;
        }
        let shift = if bit(w, 12) { size.trailing_zeros() as u8 } else { 0 };
        let ext = [
            Extend::Uxtb,
            Extend::Uxth,
            Extend::Uxtw,
            Extend::Uxtx,
            Extend::Sxtb,
            Extend::Sxth,
            Extend::Sxtw,
            Extend::Sxtx,
        ][option as usize];
        Addr::Reg { base: sp(rn), rm: xr(bits(w, 20, 16)), ext, shift }
    } else {
        return Kind::Unknown;
    };
    if load { s(Simd::Load { rt, size, addr }) } else { s(Simd::Store { rt, size, addr }) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode;

    fn d(w: u32) -> Simd {
        match decode(0x1000, w) {
            Kind::Simd(s) => s,
            k => panic!("{w:#010x} decoded as {k:?}"),
        }
    }

    #[test]
    fn by_element_saturating() {
        // sqdmlal v0.4s, v1.4h, v2.h[3]
        assert_eq!(
            d(0x0f723020),
            Simd::Index { sh: Shape::vec(false, 1), op: VI::Sqdmlal, rd: 0, rn: 1, rm: 2, idx: 3 }
        );
        // sqdmlal2 v0.4s, v1.8h, v2.h[3]
        assert_eq!(
            d(0x4f723020),
            Simd::Index { sh: Shape::vec(true, 1), op: VI::Sqdmlal, rd: 0, rn: 1, rm: 2, idx: 3 }
        );
        // sqdmlsl v0.2d, v1.2s, v2.s[1]
        assert_eq!(
            d(0x0fa27020),
            Simd::Index { sh: Shape::vec(false, 2), op: VI::Sqdmlsl, rd: 0, rn: 1, rm: 2, idx: 1 }
        );
        // sqdmull v0.2d, v1.2s, v2.s[1]
        assert_eq!(
            d(0x0fa2b020),
            Simd::Index { sh: Shape::vec(false, 2), op: VI::Sqdmull, rd: 0, rn: 1, rm: 2, idx: 1 }
        );
        // sqdmull2 v0.4s, v1.8h, v2.h[7]
        assert_eq!(
            d(0x4f72b820),
            Simd::Index { sh: Shape::vec(true, 1), op: VI::Sqdmull, rd: 0, rn: 1, rm: 2, idx: 7 }
        );
        // sqdmull s0, h1, v2.h[3]
        assert_eq!(d(0x5f72b020), Simd::Index { sh: Shape::scalar(1), op: VI::Sqdmull, rd: 0, rn: 1, rm: 2, idx: 3 });
        // sqdmlal s0, h1, v2.h[3]
        assert_eq!(d(0x5f723020), Simd::Index { sh: Shape::scalar(1), op: VI::Sqdmlal, rd: 0, rn: 1, rm: 2, idx: 3 });
        // sqdmlsl d0, s1, v2.s[1]
        assert_eq!(d(0x5fa27020), Simd::Index { sh: Shape::scalar(2), op: VI::Sqdmlsl, rd: 0, rn: 1, rm: 2, idx: 1 });
        // sqdmull d0, s1, v2.s[3]
        assert_eq!(d(0x5fa2b820), Simd::Index { sh: Shape::scalar(2), op: VI::Sqdmull, rd: 0, rn: 1, rm: 2, idx: 3 });
        // sqrdmlah v0.4h, v1.4h, v2.h[3]
        assert_eq!(
            d(0x2f72d020),
            Simd::Index { sh: Shape::vec(false, 1), op: VI::Sqrdmlah, rd: 0, rn: 1, rm: 2, idx: 3 }
        );
        // sqrdmlah v0.8h, v1.8h, v2.h[7]
        assert_eq!(
            d(0x6f72d820),
            Simd::Index { sh: Shape::vec(true, 1), op: VI::Sqrdmlah, rd: 0, rn: 1, rm: 2, idx: 7 }
        );
        // sqrdmlah v0.2s, v1.2s, v2.s[1]
        assert_eq!(
            d(0x2fa2d020),
            Simd::Index { sh: Shape::vec(false, 2), op: VI::Sqrdmlah, rd: 0, rn: 1, rm: 2, idx: 1 }
        );
        // sqrdmlsh v0.4s, v1.4s, v2.s[3]
        assert_eq!(
            d(0x6fa2f820),
            Simd::Index { sh: Shape::vec(true, 2), op: VI::Sqrdmlsh, rd: 0, rn: 1, rm: 2, idx: 3 }
        );
        // sqrdmlsh v0.4h, v1.4h, v2.h[3]
        assert_eq!(
            d(0x2f72f020),
            Simd::Index { sh: Shape::vec(false, 1), op: VI::Sqrdmlsh, rd: 0, rn: 1, rm: 2, idx: 3 }
        );
        // sqrdmlah h0, h1, v2.h[3]
        assert_eq!(d(0x7f72d020), Simd::Index { sh: Shape::scalar(1), op: VI::Sqrdmlah, rd: 0, rn: 1, rm: 2, idx: 3 });
        // sqrdmlah s0, s1, v2.s[1]
        assert_eq!(d(0x7fa2d020), Simd::Index { sh: Shape::scalar(2), op: VI::Sqrdmlah, rd: 0, rn: 1, rm: 2, idx: 1 });
        // sqrdmlsh s0, s1, v2.s[3]
        assert_eq!(d(0x7fa2f820), Simd::Index { sh: Shape::scalar(2), op: VI::Sqrdmlsh, rd: 0, rn: 1, rm: 2, idx: 3 });
        // sqrdmlsh h0, h1, v2.h[5]
        assert_eq!(d(0x7f52f820), Simd::Index { sh: Shape::scalar(1), op: VI::Sqrdmlsh, rd: 0, rn: 1, rm: 2, idx: 5 });
        // fminp v0.2d, v1.2d, v24.2d (the 6ef8fxxx words)
        assert_eq!(d(0x6ef8f420), Simd::V3 { sh: Shape::vec(true, 3), op: V3::Fminp, rd: 0, rn: 1, rm: 24 });
        // Unallocated: size 00 for the long forms, U=1 opcode 0011, and scalar size 00.
        for w in [0x0f003020u32, 0x2f003020, 0x5f003020] {
            assert_eq!(decode(0x1000, w), Kind::Unknown, "{w:#010x}");
        }
    }

    // Encodings from llvm-mc -triple=aarch64 -show-encoding.
    #[test]
    fn scalar_fp() {
        // fadd s0, s1, s2
        assert_eq!(d(0x1e222820), Simd::F2 { es: 2, op: F2::Add, rd: 0, rn: 1, rm: 2 });
        // fmadd d0, d1, d2, d3
        assert_eq!(d(0x1f420c20), Simd::F3 { es: 3, neg_prod: false, neg_acc: false, rd: 0, rn: 1, rm: 2, ra: 3 });
        // fcmp s1, #0.0
        assert_eq!(d(0x1e202028), Simd::FCmp { es: 2, rn: 1, rm: None });
        // fmov s0, #1.0
        assert_eq!(d(0x1e2e1000), Simd::FImm { es: 2, rd: 0, bits: 0x3f80_0000 });
        // fmov d0, #-2.5
        assert_eq!(d(0x1e709000), Simd::FImm { es: 3, rd: 0, bits: 0xc004_0000_0000_0000 });
        // fcvtzs w0, s1
        assert_eq!(
            d(0x1e380020),
            Simd::FpToInt { sf: false, es: 2, signed: true, rnd: Rnd::Zero, fbits: 0, rd: Reg::X(0), rn: 1 }
        );
        // scvtf d0, x1
        assert_eq!(d(0x9e620020), Simd::IntToFp { sf: true, es: 3, signed: true, fbits: 0, rd: 0, rn: Reg::X(1) });
        // fcvt d0, s1
        assert_eq!(d(0x1e22c020), Simd::F1 { es: 2, op: F1::Cvt(3), rd: 0, rn: 1 });
        // fmov x0, d1
        assert_eq!(d(0x9e660020), Simd::FMovGp { to_gp: true, sf: true, top: false, gp: Reg::X(0), v: 1 });
    }

    #[test]
    fn vector() {
        // add v0.4s, v1.4s, v2.4s
        assert_eq!(d(0x4ea28420), Simd::V3 { sh: Shape::vec(true, 2), op: V3::Add, rd: 0, rn: 1, rm: 2 });
        // fmla v0.4s, v1.4s, v2.s[1]
        assert_eq!(d(0x4fa21020), Simd::Index { sh: Shape::vec(true, 2), op: VI::Fmla, rd: 0, rn: 1, rm: 2, idx: 1 });
        // movi v0.16b, #0xff
        assert_eq!(d(0x4f07e7e0), Simd::VImm { q: true, es: 0, op: 0, imm: 0xff, rd: 0 });
        // umov w0, v1.s[2]
        assert_eq!(d(0x0e143c20), Simd::Mov { es: 2, signed: false, to64: false, rd: Reg::X(0), rn: 1, idx: 2 });
        // ushr v0.8h, v1.8h, #3
        assert_eq!(d(0x6f1d0420), Simd::Shift { sh: Shape::vec(true, 1), op: Sh::Ushr, shift: 3, rd: 0, rn: 1 });
        // addv s0, v1.4s
        assert_eq!(d(0x4eb1b820), Simd::Across { q: true, es: 2, op: Across::Addv, rd: 0, rn: 1 });
        // ld1 {v0.4s, v1.4s}, [x0], #32
        assert_eq!(
            d(0x4cdfa800),
            Simd::Multi { load: true, q: true, es: 2, selem: 1, regs: 2, rt: 0, rn: Reg::X(0), post: Post::Imm }
        );
        // sqshl v0.16b, v0.16b, v1.16b; uqrshl d3, d4, d5
        assert_eq!(d(0x4e214c00), Simd::V3 { sh: Shape::vec(true, 0), op: V3::Sqshl, rd: 0, rn: 0, rm: 1 });
        assert_eq!(d(0x7ee55c83), Simd::V3 { sh: Shape::scalar(3), op: V3::Uqrshl, rd: 3, rn: 4, rm: 5 });
        // ldr q0, [x1, #16]
        assert_eq!(
            d(0x3dc00420),
            Simd::Load { rt: 0, size: 16, addr: Addr::Imm { base: Reg::X(1), off: 16, mode: IdxMode::Offset } }
        );
    }
}
