//! AArch64 instruction decoder: 32-bit words to [`Kind`], with register meanings resolved
//! (register 31 as XZR or SP depending on the encoding) and PC-relative targets made absolute.
//!
//! Coverage: the A64 base integer instruction set user code uses, with exclusives,
//! acquire/release and LSE atomics; scalar FP and Advanced SIMD in [`crate::simd`].

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reg {
    X(u8),
    Zr,
    Sp,
}

fn rz(n: u32) -> Reg {
    if n == 31 { Reg::Zr } else { Reg::X(n as u8) }
}

fn rs(n: u32) -> Reg {
    if n == 31 { Reg::Sp } else { Reg::X(n as u8) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extend {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

impl Extend {
    fn from(option: u32) -> Extend {
        [Extend::Uxtb, Extend::Uxth, Extend::Uxtw, Extend::Uxtx, Extend::Sxtb, Extend::Sxth, Extend::Sxtw, Extend::Sxtx]
            [option as usize]
    }

    /// (source bits, signed)
    pub fn source(self) -> (u32, bool) {
        match self {
            Extend::Uxtb => (8, false),
            Extend::Uxth => (16, false),
            Extend::Uxtw => (32, false),
            Extend::Uxtx => (64, false),
            Extend::Sxtb => (8, true),
            Extend::Sxth => (16, true),
            Extend::Sxtw => (32, true),
            Extend::Sxtx => (64, true),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Orr,
    Eor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovOp {
    N,
    Z,
    K,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BfOp {
    Sbfm,
    Bfm,
    Ubfm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdxMode {
    Offset,
    Pre,
    Post,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Addr {
    Imm { base: Reg, off: i64, mode: IdxMode },
    Reg { base: Reg, rm: Reg, ext: Extend, shift: u8 },
    Lit(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadExt {
    Zero,
    /// Sign-extend to 32 bits (W destination).
    Sign32,
    /// Sign-extend to 64 bits.
    Sign64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Reg(Reg),
    Imm(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsOp {
    Sel,
    Inc,
    Inv,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dp1Op {
    Rbit,
    Rev16,
    Rev32,
    Rev,
    Clz,
    Cls,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dp2Op {
    UDiv,
    SDiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dp3Op {
    Madd,
    Msub,
    Smaddl,
    Smsubl,
    Umaddl,
    Umsubl,
    Smulh,
    Umulh,
}

/// LSE atomic memory operations (LDADD .. LDUMIN, SWP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Adr {
        rd: Reg,
        target: u64,
    },
    AddSubImm {
        sf: bool,
        sub: bool,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        imm: u64,
    },
    LogicImm {
        sf: bool,
        op: LogicOp,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        imm: u64,
    },
    MovWide {
        sf: bool,
        op: MovOp,
        rd: Reg,
        imm16: u64,
        shift: u32,
    },
    Bitfield {
        sf: bool,
        op: BfOp,
        rd: Reg,
        rn: Reg,
        immr: u32,
        imms: u32,
    },
    Extr {
        sf: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        lsb: u32,
    },

    B {
        target: u64,
        link: bool,
    },
    BCond {
        cond: u32,
        target: u64,
    },
    Cbz {
        sf: bool,
        nz: bool,
        rt: Reg,
        target: u64,
    },
    Tbz {
        nz: bool,
        rt: Reg,
        bit: u32,
        target: u64,
    },
    Br {
        rn: Reg,
        link: bool,
    },
    Ret {
        rn: Reg,
    },
    Svc {
        imm: u32,
    },
    Brk {
        imm: u32,
    },
    Hint,
    Barrier,
    /// DC CVAC/CVAU/CIVAC/CVAP/CVADP and IC IVAU: cache maintenance, which needs nothing on a
    /// host that never executes guest memory.
    CacheMaint,
    /// PACGA: a generic pointer-authentication code, computed by `helpers::PACGA`.
    PacGa {
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    /// STG, STZG, ST2G, STZ2G: tag stores with the addressing mode's writeback. Memory tags are
    /// not kept; the zeroing forms clear `granules` 16-byte granules at the aligned address.
    TagStore {
        zero: bool,
        granules: u32,
        addr: Addr,
    },
    /// LDG: Rt gets the allocation tag of its granule. Memory tags are not kept, so this clears
    /// the tag bits of Rt.
    TagLdg {
        rt: Reg,
    },
    /// IRG (`gmi` false): Rd = Rn with no tag inserted, so Rn. GMI (`gmi` true): Rd = Rm | (1 << tag of Rn).
    TagIrg {
        rd: Reg,
        rn: Reg,
        rm: Reg,
        gmi: bool,
    },
    /// ADDG and SUBG: the address moves by `off` (uimm6 << 4); the tag of Rn is kept (uimm4 is
    /// not applied).
    TagAddg {
        sub: bool,
        rd: Reg,
        rn: Reg,
        off: u64,
    },
    /// CRC32{B,H,W,X} and CRC32C{..}: `sz` is log2 of the data size in bytes.
    Crc32 {
        c: bool,
        sz: u32,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Mrs {
        rt: Reg,
        sysreg: u32,
    },
    Msr {
        sysreg: u32,
        rt: Reg,
    },

    Load {
        rt: Reg,
        size: u32,
        ext: LoadExt,
        addr: Addr,
    },
    Store {
        rt: Reg,
        size: u32,
        addr: Addr,
    },
    Pair {
        load: bool,
        size: u32,
        ext: LoadExt,
        rt: Reg,
        rt2: Reg,
        base: Reg,
        off: i64,
        mode: IdxMode,
    },
    Prfm,
    /// LDXR / LDAXR, and LDXP / LDAXP when `rt2` is set (`size` is per register).
    LoadEx {
        size: u32,
        acq: bool,
        rt: Reg,
        rt2: Option<Reg>,
        rn: Reg,
    },
    /// STXR / STLXR, and STXP / STLXP when `rt2` is set; `rs` receives the status.
    StoreEx {
        size: u32,
        rel: bool,
        rs: Reg,
        rt: Reg,
        rt2: Option<Reg>,
        rn: Reg,
    },
    /// LDAR / LDLAR, or LDAPR (`rcpc`: acquire without the store-release ordering).
    LoadAcq {
        size: u32,
        rcpc: bool,
        rt: Reg,
        rn: Reg,
    },
    /// STLR / STLLR.
    StoreRel {
        size: u32,
        rt: Reg,
        rn: Reg,
    },
    /// CAS, or CASP (`pair`: rs, rs+1 and rt, rt+1; `size` is per register).
    Cas {
        size: u32,
        pair: bool,
        acq: bool,
        rel: bool,
        rs: Reg,
        rt: Reg,
        rn: Reg,
    },
    /// LSE atomic: old value of [rn] into rt, op(old, rs) stored.
    Atomic {
        size: u32,
        op: AtomOp,
        acq: bool,
        rel: bool,
        rs: Reg,
        rt: Reg,
        rn: Reg,
    },
    Clrex,
    /// Scalar floating point, Advanced SIMD, and SIMD&FP loads and stores.
    Simd(crate::simd::Simd),

    LogicReg {
        sf: bool,
        op: LogicOp,
        invert: bool,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        amount: u32,
    },
    AddSubReg {
        sf: bool,
        sub: bool,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        amount: u32,
    },
    AddSubExt {
        sf: bool,
        sub: bool,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ext: Extend,
        amount: u32,
    },
    AddSubCarry {
        sf: bool,
        sub: bool,
        setflags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    CondCmp {
        sf: bool,
        sub: bool,
        rn: Reg,
        op2: Operand,
        nzcv: u32,
        cond: u32,
    },
    CondSel {
        sf: bool,
        op: CsOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        cond: u32,
    },
    Dp1 {
        sf: bool,
        op: Dp1Op,
        rd: Reg,
        rn: Reg,
    },
    Dp2 {
        sf: bool,
        op: Dp2Op,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Dp3 {
        sf: bool,
        op: Dp3Op,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
    },

    Unknown,
}

impl Kind {
    /// Ends a straight-line run: nothing after it in memory is reached from it.
    pub fn ends_run(&self) -> bool {
        matches!(
            self,
            Kind::B { link: false, .. }
                | Kind::BCond { .. }
                | Kind::Cbz { .. }
                | Kind::Tbz { .. }
                | Kind::Br { link: false, .. }
                | Kind::Ret { .. }
                | Kind::Brk { .. }
                | Kind::Unknown
        )
    }
}

/// System register numbers as (o0:op1:CRn:CRm:op2), the 15 bits [19:5] of MRS/MSR.
pub mod sysreg {
    pub const NZCV: u32 = 0x5a10;
    pub const FPCR: u32 = 0x5a20;
    pub const FPSR: u32 = 0x5a21;
    pub const TPIDR_EL0: u32 = 0x5e82;
    pub const TPIDRRO_EL0: u32 = 0x5e83;
    pub const CNTFRQ_EL0: u32 = 0x5f00;
    pub const CNTVCT_EL0: u32 = 0x5f02;
    pub const CNTPCT_EL0: u32 = 0x5f01;
    pub const CTR_EL0: u32 = 0x5801;
    pub const DCZID_EL0: u32 = 0x5807;
}

fn bits(w: u32, hi: u32, lo: u32) -> u32 {
    let n = hi - lo + 1;
    if n == 32 { w } else { (w >> lo) & ((1u32 << n) - 1) }
}

fn bit(w: u32, i: u32) -> bool {
    (w >> i) & 1 == 1
}

fn sext(v: u64, n: u32) -> i64 {
    ((v << (64 - n)) as i64) >> (64 - n)
}

fn rel(pc: u64, imm: u32, n: u32) -> u64 {
    (pc as i64).wrapping_add(sext(imm as u64, n) << 2) as u64
}

fn shift_of(v: u32) -> Shift {
    [Shift::Lsl, Shift::Lsr, Shift::Asr, Shift::Ror][v as usize]
}

/// The Arm ARM's DecodeBitMasks for logical immediates (the wmask).
pub fn decode_bit_masks(n: u32, imms: u32, immr: u32, datasize: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    if esize > datasize {
        return None;
    }
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let welem: u64 = if s + 1 >= 64 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
    let emask: u64 = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let rot = if r == 0 { welem } else { ((welem >> r) | (welem << (esize - r))) & emask };
    let mut out = 0u64;
    let mut i = 0;
    while i < datasize {
        out |= rot << i;
        i += esize;
    }
    Some(if datasize == 32 { out & 0xffff_ffff } else { out })
}

pub fn decode(pc: u64, w: u32) -> Kind {
    let op0 = bits(w, 28, 25);
    match op0 {
        0b1000 | 0b1001 => dp_imm(pc, w),
        0b1010 | 0b1011 => branch_sys(pc, w),
        0b0101 | 0b1101 => dp_reg(w),
        0b0111 | 0b1111 => crate::simd::decode_dp(w),
        _ if op0 & 0b0101 == 0b0100 => ldst(pc, w),
        _ => Kind::Unknown,
    }
}

fn dp_imm(pc: u64, w: u32) -> Kind {
    let sf = bit(w, 31);
    let rd = bits(w, 4, 0);
    let rn = bits(w, 9, 5);
    match bits(w, 25, 23) {
        0b000 | 0b001 => {
            let imm = sext(((bits(w, 23, 5) as u64) << 2) | bits(w, 30, 29) as u64, 21);
            let target = if bit(w, 31) {
                ((pc & !0xfff) as i64).wrapping_add(imm << 12) as u64
            } else {
                (pc as i64).wrapping_add(imm) as u64
            };
            Kind::Adr { rd: rz(rd), target }
        }
        0b010 => {
            let setflags = bit(w, 29);
            let imm = (bits(w, 21, 10) as u64) << if bit(w, 22) { 12 } else { 0 };
            Kind::AddSubImm {
                sf,
                sub: bit(w, 30),
                setflags,
                rd: if setflags { rz(rd) } else { rs(rd) },
                rn: rs(rn),
                imm,
            }
        }
        0b100 => {
            let opc = bits(w, 30, 29);
            let n = bits(w, 22, 22);
            if !sf && n == 1 {
                return Kind::Unknown;
            }
            let Some(imm) = decode_bit_masks(n, bits(w, 15, 10), bits(w, 21, 16), if sf { 64 } else { 32 }) else {
                return Kind::Unknown;
            };
            let setflags = opc == 3;
            let op = [LogicOp::And, LogicOp::Orr, LogicOp::Eor, LogicOp::And][opc as usize];
            Kind::LogicImm { sf, op, setflags, rd: if setflags { rz(rd) } else { rs(rd) }, rn: rz(rn), imm }
        }
        0b101 => {
            let opc = bits(w, 30, 29);
            let hw = bits(w, 22, 21);
            if opc == 1 || (!sf && hw > 1) {
                return Kind::Unknown;
            }
            let op = match opc {
                0 => MovOp::N,
                2 => MovOp::Z,
                _ => MovOp::K,
            };
            Kind::MovWide { sf, op, rd: rz(rd), imm16: bits(w, 20, 5) as u64, shift: hw * 16 }
        }
        0b110 => {
            let opc = bits(w, 30, 29);
            let immr = bits(w, 21, 16);
            let imms = bits(w, 15, 10);
            if opc == 3 || bit(w, 22) != sf || (!sf && (immr > 31 || imms > 31)) {
                return Kind::Unknown;
            }
            let op = [BfOp::Sbfm, BfOp::Bfm, BfOp::Ubfm][opc as usize];
            Kind::Bitfield { sf, op, rd: rz(rd), rn: rz(rn), immr, imms }
        }
        0b111 => {
            let lsb = bits(w, 15, 10);
            if bits(w, 30, 29) != 0 || bit(w, 21) || bit(w, 22) != sf || (!sf && lsb > 31) {
                return Kind::Unknown;
            }
            Kind::Extr { sf, rd: rz(rd), rn: rz(rn), rm: rz(bits(w, 20, 16)), lsb }
        }
        // ADDG / SUBG: sf=1, S=0, op = bit 30, bit 22 = 0, bits 15:14 = 0 (uimm4 is the tag offset).
        0b011 if sf && !bit(w, 29) && !bit(w, 22) && bits(w, 15, 14) == 0 => {
            Kind::TagAddg { sub: bit(w, 30), rd: rs(rd), rn: rs(rn), off: (bits(w, 21, 16) as u64) << 4 }
        }
        _ => Kind::Unknown,
    }
}

fn branch_sys(pc: u64, w: u32) -> Kind {
    if w & 0x7c00_0000 == 0x1400_0000 {
        return Kind::B { target: rel(pc, bits(w, 25, 0), 26), link: bit(w, 31) };
    }
    if w & 0x7e00_0000 == 0x3400_0000 {
        return Kind::Cbz {
            sf: bit(w, 31),
            nz: bit(w, 24),
            rt: rz(bits(w, 4, 0)),
            target: rel(pc, bits(w, 23, 5), 19),
        };
    }
    if w & 0x7e00_0000 == 0x3600_0000 {
        return Kind::Tbz {
            nz: bit(w, 24),
            rt: rz(bits(w, 4, 0)),
            bit: (bits(w, 31, 31) << 5) | bits(w, 23, 19),
            target: rel(pc, bits(w, 18, 5), 14),
        };
    }
    if w & 0xff00_0000 == 0x5400_0000 {
        return Kind::BCond { cond: bits(w, 3, 0), target: rel(pc, bits(w, 23, 5), 19) };
    }
    if w & 0xff00_0000 == 0xd400_0000 {
        let imm = bits(w, 20, 5);
        return match (bits(w, 23, 21), bits(w, 1, 0)) {
            (0, 1) => Kind::Svc { imm },
            (1, 0) => Kind::Brk { imm },
            _ => Kind::Unknown,
        };
    }
    if w & 0xffff_f01f == 0xd503_201f {
        return Kind::Hint;
    }
    if w & 0xffff_f0ff == 0xd503_305f {
        return Kind::Clrex;
    }
    if w & 0xffff_f01f == 0xd503_301f {
        return Kind::Barrier;
    }
    if matches!(w & 0xffff_ffe0, 0xd50b_7a20 | 0xd50b_7b20 | 0xd50b_7c20 | 0xd50b_7d20 | 0xd50b_7e20 | 0xd50b_7520) {
        return Kind::CacheMaint;
    }
    if w & 0xfff0_0000 == 0xd530_0000 {
        return Kind::Mrs { rt: rz(bits(w, 4, 0)), sysreg: bits(w, 19, 5) };
    }
    if w & 0xfff0_0000 == 0xd510_0000 {
        return Kind::Msr { sysreg: bits(w, 19, 5), rt: rz(bits(w, 4, 0)) };
    }
    if w & 0xfe00_0000 == 0xd600_0000 {
        let rn_raw = bits(w, 9, 5);
        let rn = rz(rn_raw);
        let (op2, op3, op4) = (bits(w, 20, 16), bits(w, 15, 10), bits(w, 4, 0));
        if op2 != 0x1f {
            return Kind::Unknown;
        }
        // The pointer-authentication forms (PAC and AUT are the identity, so they are the plain
        // branches): BRAAZ/BRABZ, BLRAAZ/BLRABZ and RETAA/RETAB have op4 = 31 (no modifier register);
        // BRAA/BRAB/BLRAA/BLRAB (opc 8 and 9) take the modifier in op4. RETAA/RETAB have Rn = 31.
        return match (bits(w, 24, 21), op3) {
            (0, 0) if op4 == 0 => Kind::Br { rn, link: false },
            (1, 0) if op4 == 0 => Kind::Br { rn, link: true },
            (2, 0) if op4 == 0 => Kind::Ret { rn },
            (0, 2 | 3) if op4 == 31 => Kind::Br { rn, link: false },
            (1, 2 | 3) if op4 == 31 => Kind::Br { rn, link: true },
            (2, 2 | 3) if rn_raw == 31 && op4 == 31 => Kind::Ret { rn: Reg::X(30) },
            (8, 2 | 3) => Kind::Br { rn, link: false },
            (9, 2 | 3) => Kind::Br { rn, link: true },
            _ => Kind::Unknown,
        };
    }
    Kind::Unknown
}

/// Pointer authentication with one source register (PACIA .. AUTDZB, XPACI, XPACD). Pointers are
/// never signed here, so PAC and AUT leave the register unchanged and XPAC clears nothing.
fn pac_dp1(w: u32) -> Kind {
    let op = bits(w, 15, 10);
    let rn_is_31 = bits(w, 9, 5) == 31;
    match op {
        // PACIA/PACIB/PACDA/PACDB/AUTx: Rn is the modifier.
        0..=7 => Kind::Hint,
        // Z forms (PACIZA .. AUTDZB) and XPACI/XPACD: no modifier, Rn = 31.
        8..=17 if rn_is_31 => Kind::Hint,
        _ => Kind::Unknown,
    }
}

fn dp_reg(w: u32) -> Kind {
    let sf = bit(w, 31);
    let rd = rz(bits(w, 4, 0));
    let rn = bits(w, 9, 5);
    let rm = rz(bits(w, 20, 16));
    if w & 0xffff_0000 == 0xdac1_0000 {
        return pac_dp1(w);
    }
    if w & 0xffe0_fc00 == 0x9ac0_3000 {
        return Kind::PacGa { rd, rn: rz(rn), rm: rs(bits(w, 20, 16)) };
    }
    // IRG (opcode 000100) and GMI (000101): Rn may be SP, Rm is never SP.
    if w & 0xffe0_fc00 == 0x9ac0_1000 || w & 0xffe0_fc00 == 0x9ac0_1400 {
        let gmi = w & 0xffe0_fc00 == 0x9ac0_1400;
        // IRG writes Xd|SP; GMI writes Xd.
        let rd = if gmi { rz(bits(w, 4, 0)) } else { rs(bits(w, 4, 0)) };
        return Kind::TagIrg { rd, rn: rs(rn), rm, gmi };
    }
    if w & 0x1f00_0000 == 0x0a00_0000 {
        let opc = bits(w, 30, 29);
        let amount = bits(w, 15, 10);
        if !sf && amount > 31 {
            return Kind::Unknown;
        }
        return Kind::LogicReg {
            sf,
            op: [LogicOp::And, LogicOp::Orr, LogicOp::Eor, LogicOp::And][opc as usize],
            invert: bit(w, 21),
            setflags: opc == 3,
            rd,
            rn: rz(rn),
            rm,
            shift: shift_of(bits(w, 23, 22)),
            amount,
        };
    }
    if w & 0x1f20_0000 == 0x0b00_0000 {
        let sh = bits(w, 23, 22);
        let amount = bits(w, 15, 10);
        if sh == 3 || (!sf && amount > 31) {
            return Kind::Unknown;
        }
        return Kind::AddSubReg {
            sf,
            sub: bit(w, 30),
            setflags: bit(w, 29),
            rd,
            rn: rz(rn),
            rm,
            shift: shift_of(sh),
            amount,
        };
    }
    if w & 0x1fe0_0000 == 0x0b20_0000 {
        let setflags = bit(w, 29);
        let amount = bits(w, 12, 10);
        if amount > 4 {
            return Kind::Unknown;
        }
        return Kind::AddSubExt {
            sf,
            sub: bit(w, 30),
            setflags,
            rd: if setflags { rd } else { rs(bits(w, 4, 0)) },
            rn: rs(rn),
            rm,
            ext: Extend::from(bits(w, 15, 13)),
            amount,
        };
    }
    if w & 0x1fe0_fc00 == 0x1a00_0000 {
        return Kind::AddSubCarry { sf, sub: bit(w, 30), setflags: bit(w, 29), rd, rn: rz(rn), rm };
    }
    if w & 0x1fe0_0410 == 0x1a40_0000 {
        if !bit(w, 29) {
            return Kind::Unknown;
        }
        let op2 = if bit(w, 11) { Operand::Imm(bits(w, 20, 16) as u64) } else { Operand::Reg(rm) };
        return Kind::CondCmp { sf, sub: bit(w, 30), rn: rz(rn), op2, nzcv: bits(w, 3, 0), cond: bits(w, 15, 12) };
    }
    if w & 0x1fe0_0000 == 0x1a80_0000 {
        if bit(w, 29) {
            return Kind::Unknown;
        }
        let op = match (bit(w, 30), bits(w, 11, 10)) {
            (false, 0) => CsOp::Sel,
            (false, 1) => CsOp::Inc,
            (true, 0) => CsOp::Inv,
            (true, 1) => CsOp::Neg,
            _ => return Kind::Unknown,
        };
        return Kind::CondSel { sf, op, rd, rn: rz(rn), rm, cond: bits(w, 15, 12) };
    }
    if w & 0x5fe0_0000 == 0x1ac0_0000 {
        if bit(w, 29) {
            return Kind::Unknown;
        }
        if bits(w, 15, 13) == 0b010 {
            let sz = bits(w, 11, 10);
            if sf != (sz == 3) {
                return Kind::Unknown;
            }
            return Kind::Crc32 { c: bit(w, 12), sz, rd, rn: rz(rn), rm };
        }
        let op = match bits(w, 15, 10) {
            2 => Dp2Op::UDiv,
            3 => Dp2Op::SDiv,
            8 => Dp2Op::Lslv,
            9 => Dp2Op::Lsrv,
            10 => Dp2Op::Asrv,
            11 => Dp2Op::Rorv,
            _ => return Kind::Unknown,
        };
        return Kind::Dp2 { sf, op, rd, rn: rz(rn), rm };
    }
    if w & 0x5fe0_0000 == 0x5ac0_0000 {
        if bit(w, 29) || bits(w, 20, 16) != 0 {
            return Kind::Unknown;
        }
        let op = match (bits(w, 15, 10), sf) {
            (0, _) => Dp1Op::Rbit,
            (1, _) => Dp1Op::Rev16,
            (2, false) => Dp1Op::Rev,
            (2, true) => Dp1Op::Rev32,
            (3, true) => Dp1Op::Rev,
            (4, _) => Dp1Op::Clz,
            (5, _) => Dp1Op::Cls,
            _ => return Kind::Unknown,
        };
        return Kind::Dp1 { sf, op, rd, rn: rz(rn) };
    }
    if w & 0x1f00_0000 == 0x1b00_0000 {
        let op31 = bits(w, 23, 21);
        if bits(w, 30, 29) != 0 || (op31 != 0 && !sf) {
            return Kind::Unknown;
        }
        let op = match (op31, bit(w, 15)) {
            (0, false) => Dp3Op::Madd,
            (0, true) => Dp3Op::Msub,
            (1, false) => Dp3Op::Smaddl,
            (1, true) => Dp3Op::Smsubl,
            (2, false) => Dp3Op::Smulh,
            (5, false) => Dp3Op::Umaddl,
            (5, true) => Dp3Op::Umsubl,
            (6, false) => Dp3Op::Umulh,
            _ => return Kind::Unknown,
        };
        return Kind::Dp3 { sf, op, rd, rn: rz(rn), rm, ra: rz(bits(w, 14, 10)) };
    }
    Kind::Unknown
}

fn ldst_int(size: u32, opc: u32, rt: Reg, addr: Addr) -> Kind {
    match opc {
        0 => Kind::Store { rt, size, addr },
        1 => Kind::Load { rt, size, ext: LoadExt::Zero, addr },
        2 if size == 8 => Kind::Prfm,
        2 => Kind::Load { rt, size, ext: LoadExt::Sign64, addr },
        3 if size <= 2 => Kind::Load { rt, size, ext: LoadExt::Sign32, addr },
        _ => Kind::Unknown,
    }
}

/// Load/store exclusive, load-acquire / store-release and compare-and-swap (bits 29:24 = 001000).
fn ldst_excl(w: u32) -> Kind {
    let size = 1u32 << bits(w, 31, 30);
    let (o2, l, o1, o0) = (bit(w, 23), bit(w, 22), bit(w, 21), bit(w, 15));
    let (rs_, rt2, rt) = (bits(w, 20, 16), bits(w, 14, 10), bits(w, 4, 0));
    let rn = rs(bits(w, 9, 5));
    match (o2, o1) {
        (false, false) if l => Kind::LoadEx { size, acq: o0, rt: rz(rt), rt2: None, rn },
        (false, false) => Kind::StoreEx { size, rel: o0, rs: rz(rs_), rt: rz(rt), rt2: None, rn },
        (false, true) => {
            let size = if bit(w, 30) { 8 } else { 4 };
            if bit(w, 31) {
                let rt2 = Some(rz(rt2));
                if l {
                    Kind::LoadEx { size, acq: o0, rt: rz(rt), rt2, rn }
                } else {
                    Kind::StoreEx { size, rel: o0, rs: rz(rs_), rt: rz(rt), rt2, rn }
                }
            } else if rt2 != 31 || rs_ & 1 == 1 || rt & 1 == 1 {
                Kind::Unknown
            } else {
                Kind::Cas { size, pair: true, acq: l, rel: o0, rs: rz(rs_), rt: rz(rt), rn }
            }
        }
        (true, false) if l => Kind::LoadAcq { size, rcpc: false, rt: rz(rt), rn },
        (true, false) => Kind::StoreRel { size, rt: rz(rt), rn },
        (true, true) if rt2 == 31 => Kind::Cas { size, pair: false, acq: l, rel: o0, rs: rz(rs_), rt: rz(rt), rn },
        _ => Kind::Unknown,
    }
}

/// LSE atomic memory operations and LDAPR (bits 29:24 = 111000, bit 21 set, bits 11:10 = 00).
fn ldst_atomic(w: u32) -> Kind {
    let size = 1u32 << bits(w, 31, 30);
    let (acq, rel) = (bit(w, 23), bit(w, 22));
    let (rs_, rt) = (bits(w, 20, 16), rz(bits(w, 4, 0)));
    let rn = rs(bits(w, 9, 5));
    let op = match (bit(w, 15), bits(w, 14, 12)) {
        (false, opc) => {
            [AtomOp::Add, AtomOp::Clr, AtomOp::Eor, AtomOp::Set, AtomOp::Smax, AtomOp::Smin, AtomOp::Umax, AtomOp::Umin]
                [opc as usize]
        }
        (true, 0) => AtomOp::Swp,
        (true, 4) if acq && !rel && rs_ == 31 => return Kind::LoadAcq { size, rcpc: true, rt, rn },
        _ => return Kind::Unknown,
    };
    Kind::Atomic { size, op, acq, rel, rs: rz(rs_), rt, rn }
}

fn ldst(pc: u64, w: u32) -> Kind {
    let rt = bits(w, 4, 0);
    let rn = bits(w, 9, 5);
    if w & 0x3f00_0000 == 0x0800_0000 {
        return ldst_excl(w);
    }
    if w & 0x3f20_0c00 == 0x3820_0000 {
        return ldst_atomic(w);
    }
    // Tag instructions (FEAT_MTE): LDG is opc 01 with no index; the stores have index 01 (post),
    // 10 (offset) or 11 (pre) and a signed offset of granules (imm9 << 4).
    if w & 0xff20_0000 == 0xd920_0000 {
        let opc = bits(w, 23, 22);
        let index = bits(w, 11, 10);
        if opc == 1 && index == 0 {
            return Kind::TagLdg { rt: rz(rt) };
        }
        if index == 0 {
            return Kind::Unknown;
        }
        let off = sext(bits(w, 20, 12) as u64, 9) * 16;
        let mode = match index {
            1 => IdxMode::Post,
            3 => IdxMode::Pre,
            _ => IdxMode::Offset,
        };
        return Kind::TagStore {
            zero: opc & 1 != 0,
            granules: if opc & 2 != 0 { 2 } else { 1 },
            addr: Addr::Imm { base: rs(rn), off, mode },
        };
    }
    // LDRAA / LDRAB (opc key in bit 23): a 64-bit load through an authenticated base. Keys are
    // the identity, so these are plain loads from Xn|SP + a signed 10-bit offset scaled by 8.
    if w & 0xff20_0400 == 0xf820_0400 {
        let off = sext(((bit(w, 22) as u64) << 9) | bits(w, 20, 12) as u64, 10) * 8;
        let mode = if bit(w, 11) { IdxMode::Pre } else { IdxMode::Offset };
        let addr = Addr::Imm { base: rs(rn), off, mode };
        return Kind::Load { rt: rz(rt), size: 8, ext: LoadExt::Zero, addr };
    }
    if bit(w, 26) {
        return crate::simd::decode_ldst(pc, w);
    }
    if w & 0x3b00_0000 == 0x1800_0000 {
        let addr = Addr::Lit(rel(pc, bits(w, 23, 5), 19));
        return match bits(w, 31, 30) {
            0 => Kind::Load { rt: rz(rt), size: 4, ext: LoadExt::Zero, addr },
            1 => Kind::Load { rt: rz(rt), size: 8, ext: LoadExt::Zero, addr },
            2 => Kind::Load { rt: rz(rt), size: 4, ext: LoadExt::Sign64, addr },
            _ => Kind::Prfm,
        };
    }
    if w & 0x3a00_0000 == 0x2800_0000 {
        let load = bit(w, 22);
        let (size, ext) = match (bits(w, 31, 30), load) {
            (0, _) => (4, LoadExt::Zero),
            (2, _) => (8, LoadExt::Zero),
            (1, true) => (4, LoadExt::Sign64),
            _ => return Kind::Unknown,
        };
        let mode = match bits(w, 24, 23) {
            1 => IdxMode::Post,
            3 => IdxMode::Pre,
            _ => IdxMode::Offset,
        };
        let off = sext(bits(w, 21, 15) as u64, 7) * size as i64;
        return Kind::Pair { load, size, ext, rt: rz(rt), rt2: rz(bits(w, 14, 10)), base: rs(rn), off, mode };
    }
    let size = 1u32 << bits(w, 31, 30);
    let opc = bits(w, 23, 22);
    if w & 0x3b00_0000 == 0x3900_0000 {
        let off = (bits(w, 21, 10) * size) as i64;
        return ldst_int(size, opc, rz(rt), Addr::Imm { base: rs(rn), off, mode: IdxMode::Offset });
    }
    if w & 0x3b20_0000 == 0x3800_0000 {
        let mode = match bits(w, 11, 10) {
            1 => IdxMode::Post,
            3 => IdxMode::Pre,
            _ => IdxMode::Offset, // unscaled, and unprivileged (= normal at EL0)
        };
        let off = sext(bits(w, 20, 12) as u64, 9);
        return ldst_int(size, opc, rz(rt), Addr::Imm { base: rs(rn), off, mode });
    }
    if w & 0x3b20_0c00 == 0x3820_0800 {
        let option = bits(w, 15, 13);
        if option & 2 == 0 {
            return Kind::Unknown;
        }
        let shift = if bit(w, 12) { size.trailing_zeros() as u8 } else { 0 };
        return ldst_int(
            size,
            opc,
            rz(rt),
            Addr::Reg { base: rs(rn), rm: rz(bits(w, 20, 16)), ext: Extend::from(option), shift },
        );
    }
    Kind::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_immediates() {
        // and x0, x0, #0xff  (N=1 immr=0 imms=7)
        assert_eq!(decode_bit_masks(1, 7, 0, 64), Some(0xff));
        // orr w0, wzr, #0x55555555 (N=0 immr=0 imms=0b111100)
        assert_eq!(decode_bit_masks(0, 0b111100, 0, 32), Some(0x5555_5555));
        // and x0, x0, #0xfffffffffffffff0 (N=1 immr=60 imms=59)
        assert_eq!(decode_bit_masks(1, 59, 60, 64), Some(0xffff_ffff_ffff_fff0));
    }

    #[test]
    fn pointer_auth_words() {
        // Hint-space and one-source PAC/AUT/XPAC: the identity, so no effect.
        for w in [0xd503233f, 0xd50323ff, 0xdac10020, 0xdac12be2, 0xdac143e0, 0xdac147e0] {
            assert_eq!(decode(0, w), Kind::Hint, "{w:#x}");
        }
        // Opcode 18 is unallocated.
        assert_eq!(decode(0, 0xdac14800), Kind::Unknown);
        // pacga x0, x1, x2
        assert_eq!(decode(0, 0x9ac23020), Kind::PacGa { rd: Reg::X(0), rn: Reg::X(1), rm: Reg::X(2) });
        // braa x0, x1; braaz x3; blraa x1, x2; blrabz x4
        assert_eq!(decode(0, 0xd71f0801), Kind::Br { rn: Reg::X(0), link: false });
        assert_eq!(decode(0, 0xd61f087f), Kind::Br { rn: Reg::X(3), link: false });
        assert_eq!(decode(0, 0xd73f0822), Kind::Br { rn: Reg::X(1), link: true });
        assert_eq!(decode(0, 0xd63f0c9f), Kind::Br { rn: Reg::X(4), link: true });
        // retaa; retab
        assert_eq!(decode(0, 0xd65f0bff), Kind::Ret { rn: Reg::X(30) });
        assert_eq!(decode(0, 0xd65f0fff), Kind::Ret { rn: Reg::X(30) });
        // br-class with op3 = 2 and op4 = 0 is not a pointer-authenticated form.
        assert_eq!(decode(0, 0xd61f0800), Kind::Unknown);
        // ldraa x0, [x1]; ldrab x2, [sp, #-8]!; ldraa x3, [x4, #4088]
        assert_eq!(
            decode(0, 0xf8200420),
            Kind::Load {
                rt: Reg::X(0),
                size: 8,
                ext: LoadExt::Zero,
                addr: Addr::Imm { base: Reg::X(1), off: 0, mode: IdxMode::Offset }
            }
        );
        assert_eq!(
            decode(0, 0xf8ffffe2),
            Kind::Load {
                rt: Reg::X(2),
                size: 8,
                ext: LoadExt::Zero,
                addr: Addr::Imm { base: Reg::Sp, off: -8, mode: IdxMode::Pre }
            }
        );
        assert_eq!(
            decode(0, 0xf83ff483),
            Kind::Load {
                rt: Reg::X(3),
                size: 8,
                ext: LoadExt::Zero,
                addr: Addr::Imm { base: Reg::X(4), off: 4088, mode: IdxMode::Offset }
            }
        );
    }

    #[test]
    fn memory_tag_words() {
        let imm = |base, off, mode| Addr::Imm { base, off, mode };
        // stg x0, [x1]; stg x0, [x1, #16]!; stg x0, [x1], #-16
        assert_eq!(
            decode(0, 0xd9200820),
            Kind::TagStore { zero: false, granules: 1, addr: imm(Reg::X(1), 0, IdxMode::Offset) }
        );
        assert_eq!(
            decode(0, 0xd9201c20),
            Kind::TagStore { zero: false, granules: 1, addr: imm(Reg::X(1), 16, IdxMode::Pre) }
        );
        assert_eq!(
            decode(0, 0xd93ff420),
            Kind::TagStore { zero: false, granules: 1, addr: imm(Reg::X(1), -16, IdxMode::Post) }
        );
        // stzg x2, [sp, #32]; st2g x3, [x4], #32; stz2g x5, [x6, #-48]!
        assert_eq!(
            decode(0, 0xd9602be2),
            Kind::TagStore { zero: true, granules: 1, addr: imm(Reg::Sp, 32, IdxMode::Offset) }
        );
        assert_eq!(
            decode(0, 0xd9a02483),
            Kind::TagStore { zero: false, granules: 2, addr: imm(Reg::X(4), 32, IdxMode::Post) }
        );
        assert_eq!(
            decode(0, 0xd9ffdcc5),
            Kind::TagStore { zero: true, granules: 2, addr: imm(Reg::X(6), -48, IdxMode::Pre) }
        );
        // ldg x7, [x8, #16]
        assert_eq!(decode(0, 0xd9601107), Kind::TagLdg { rt: Reg::X(7) });
        // Index 00 with opc other than LDG is unallocated.
        assert_eq!(decode(0, 0xd9200020), Kind::Unknown);
        // irg x0, x1, x2; irg sp, sp, x2; gmi x0, x1, x2; gmi xzr, x1, x2
        assert_eq!(decode(0, 0x9ac21020), Kind::TagIrg { rd: Reg::X(0), rn: Reg::X(1), rm: Reg::X(2), gmi: false });
        assert_eq!(decode(0, 0x9ac213ff), Kind::TagIrg { rd: Reg::Sp, rn: Reg::Sp, rm: Reg::X(2), gmi: false });
        assert_eq!(decode(0, 0x9ac21420), Kind::TagIrg { rd: Reg::X(0), rn: Reg::X(1), rm: Reg::X(2), gmi: true });
        assert_eq!(decode(0, 0x9ac2143f), Kind::TagIrg { rd: Reg::Zr, rn: Reg::X(1), rm: Reg::X(2), gmi: true });
        // addg x0, x1, #32, #5; subg sp, sp, #16, #0; addg x3, sp, #240, #15
        assert_eq!(decode(0, 0x91821420), Kind::TagAddg { sub: false, rd: Reg::X(0), rn: Reg::X(1), off: 32 });
        assert_eq!(decode(0, 0xd18103ff), Kind::TagAddg { sub: true, rd: Reg::Sp, rn: Reg::Sp, off: 16 });
        assert_eq!(decode(0, 0x918f3fe3), Kind::TagAddg { sub: false, rd: Reg::X(3), rn: Reg::Sp, off: 240 });
    }

    #[test]
    fn some_words() {
        assert_eq!(decode(0, 0xd65f03c0), Kind::Ret { rn: Reg::X(30) });
        assert_eq!(decode(0x1000, 0x94000002), Kind::B { target: 0x1008, link: true });
        // stp x29, x30, [sp, #-16]!
        assert_eq!(
            decode(0, 0xa9bf7bfd),
            Kind::Pair {
                load: false,
                size: 8,
                ext: LoadExt::Zero,
                rt: Reg::X(29),
                rt2: Reg::X(30),
                base: Reg::Sp,
                off: -16,
                mode: IdxMode::Pre
            }
        );
        // mov x29, sp  (add x29, sp, #0)
        assert_eq!(
            decode(0, 0x910003fd),
            Kind::AddSubImm { sf: true, sub: false, setflags: false, rd: Reg::X(29), rn: Reg::Sp, imm: 0 }
        );
        // ldaxr w8, [x0]; stlxr w9, w10, [x0]; ldxp x2, x3, [x1]; casal x4, x5, [sp]
        assert_eq!(decode(0, 0x885ffc08), Kind::LoadEx { size: 4, acq: true, rt: Reg::X(8), rt2: None, rn: Reg::X(0) });
        assert_eq!(
            decode(0, 0x8809fc0a),
            Kind::StoreEx { size: 4, rel: true, rs: Reg::X(9), rt: Reg::X(10), rt2: None, rn: Reg::X(0) }
        );
        assert_eq!(
            decode(0, 0xc87f0c22),
            Kind::LoadEx { size: 8, acq: false, rt: Reg::X(2), rt2: Some(Reg::X(3)), rn: Reg::X(1) }
        );
        assert_eq!(
            decode(0, 0xc8e4ffe5),
            Kind::Cas { size: 8, pair: false, acq: true, rel: true, rs: Reg::X(4), rt: Reg::X(5), rn: Reg::Sp }
        );
        // ldaddal w1, w2, [x0]; swpb w3, w4, [x5]; ldapr x6, [x7]; stlr x1, [x2]; clrex
        assert_eq!(
            decode(0, 0xb8e10002),
            Kind::Atomic {
                size: 4,
                op: AtomOp::Add,
                acq: true,
                rel: true,
                rs: Reg::X(1),
                rt: Reg::X(2),
                rn: Reg::X(0)
            }
        );
        assert_eq!(
            decode(0, 0x382380a4),
            Kind::Atomic {
                size: 1,
                op: AtomOp::Swp,
                acq: false,
                rel: false,
                rs: Reg::X(3),
                rt: Reg::X(4),
                rn: Reg::X(5)
            }
        );
        assert_eq!(decode(0, 0xf8bfc0e6), Kind::LoadAcq { size: 8, rcpc: true, rt: Reg::X(6), rn: Reg::X(7) });
        assert_eq!(decode(0, 0xc89ffc41), Kind::StoreRel { size: 8, rt: Reg::X(1), rn: Reg::X(2) });
        assert_eq!(decode(0, 0xd503305f), Kind::Clrex);
        // cmp w0, #5 (subs wzr, w0, #5)
        assert_eq!(
            decode(0, 0x7100141f),
            Kind::AddSubImm { sf: false, sub: true, setflags: true, rd: Reg::Zr, rn: Reg::X(0), imm: 5 }
        );
    }
}
