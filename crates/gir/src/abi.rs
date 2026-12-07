//! The guest context as the runtime ABI defines it: the Rust mirror of `ThCtx` in
//! `runtime/include/theseus/rt.h`. Code generators address guest state through [`loc_off`], the
//! runtime's Rust half uses [`Ctx`] directly.

use crate::Loc;
use std::mem::offset_of;

/// The runtime ABI version; must equal `THESEUS_ABI_VERSION` in rt.h.
pub const ABI_VERSION: u32 = 4;

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct Ctx {
    pub x: [u64; 31],
    pub sp: u64,
    /// Last known guest pc (SVC, trap), and the target address handed to the interpreter.
    pub pc: u64,
    pub n: u8,
    pub z: u8,
    pub c: u8,
    pub v: u8,
    pub pad0: u32,
    pub tpidr: u64,
    pub tpidrro: u64,
    pub excl_addr: u64,
    /// Low and high halves of the exclusive monitor's value.
    pub excl_val: [u64; 2],
    pub fpcr: u32,
    pub fpsr: u32,
    /// V0..V31, low and high halves.
    pub vreg: [[u64; 2]; 32],
}

pub const OFF_PC: u64 = offset_of!(Ctx, pc) as u64;
pub const OFF_TPIDR: u64 = offset_of!(Ctx, tpidr) as u64;
pub const OFF_TPIDRRO: u64 = offset_of!(Ctx, tpidrro) as u64;
pub const OFF_FPCR: u64 = offset_of!(Ctx, fpcr) as u64;
pub const OFF_FPSR: u64 = offset_of!(Ctx, fpsr) as u64;

/// System registers the context holds (front-end encoding, AArch64 for now).
pub const SYS_TPIDR_EL0: u32 = 0x5e82;
pub const SYS_TPIDRRO_EL0: u32 = 0x5e83;
pub const SYS_FPCR: u32 = 0x5a20;
pub const SYS_FPSR: u32 = 0x5a21;

/// Byte offset of a guest location in the context.
pub const fn loc_off(l: Loc) -> u64 {
    (match l {
        Loc::X(n) => offset_of!(Ctx, x) + 8 * n as usize,
        Loc::Sp => offset_of!(Ctx, sp),
        Loc::N => offset_of!(Ctx, n),
        Loc::Z => offset_of!(Ctx, z),
        Loc::C => offset_of!(Ctx, c),
        Loc::V => offset_of!(Ctx, v),
        Loc::ExclAddr => offset_of!(Ctx, excl_addr),
        Loc::ExclVal => offset_of!(Ctx, excl_val),
        Loc::Q(n) => offset_of!(Ctx, vreg) + 16 * n as usize,
    }) as u64
}

impl Ctx {
    pub fn get(&self, l: Loc) -> u128 {
        match l {
            Loc::X(n) => self.x[n as usize] as u128,
            Loc::Sp => self.sp as u128,
            Loc::N => self.n as u128,
            Loc::Z => self.z as u128,
            Loc::C => self.c as u128,
            Loc::V => self.v as u128,
            Loc::ExclAddr => self.excl_addr as u128,
            Loc::ExclVal => (self.excl_val[1] as u128) << 64 | self.excl_val[0] as u128,
            Loc::Q(n) => {
                let [lo, hi] = self.vreg[n as usize];
                (hi as u128) << 64 | lo as u128
            }
        }
    }

    /// `v` is truncated to the location's type (flags take the low bit).
    pub fn set(&mut self, l: Loc, v: u128) {
        match l {
            Loc::X(n) => self.x[n as usize] = v as u64,
            Loc::Sp => self.sp = v as u64,
            Loc::N => self.n = (v & 1) as u8,
            Loc::Z => self.z = (v & 1) as u8,
            Loc::C => self.c = (v & 1) as u8,
            Loc::V => self.v = (v & 1) as u8,
            Loc::ExclAddr => self.excl_addr = v as u64,
            Loc::ExclVal => self.excl_val = [v as u64, (v >> 64) as u64],
            Loc::Q(n) => self.vreg[n as usize] = [v as u64, (v >> 64) as u64],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The offsets rt.h asserts.
    #[test]
    fn layout_matches_rt_h() {
        assert_eq!(loc_off(Loc::X(0)), 0);
        assert_eq!(loc_off(Loc::Sp), 248);
        assert_eq!(OFF_PC, 256);
        assert_eq!(loc_off(Loc::N), 264);
        assert_eq!(loc_off(Loc::V), 267);
        assert_eq!(OFF_TPIDR, 272);
        assert_eq!(OFF_TPIDRRO, 280);
        assert_eq!(loc_off(Loc::ExclAddr), 288);
        assert_eq!(loc_off(Loc::ExclVal), 296);
        assert_eq!(OFF_FPCR, 312);
        assert_eq!(OFF_FPSR, 316);
        assert_eq!(loc_off(Loc::Q(0)), 320);
        assert_eq!(loc_off(Loc::Q(31)), 816);
        assert_eq!(std::mem::size_of::<Ctx>(), 832);
    }
}
