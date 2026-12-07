//! The guest context as the runtime ABI defines it: the Rust mirror of `ThCtx` in
//! `runtime/include/theseus/rt.h`. Code generators address guest state through [`loc_off`], the
//! runtime's Rust half uses [`Ctx`] directly.

use crate::Loc;
use std::mem::offset_of;

/// The runtime ABI version; must equal `THESEUS_ABI_VERSION` in rt.h.
pub const ABI_VERSION: u32 = 2;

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
}

pub const OFF_PC: u64 = offset_of!(Ctx, pc) as u64;
pub const OFF_TPIDR: u64 = offset_of!(Ctx, tpidr) as u64;
pub const OFF_TPIDRRO: u64 = offset_of!(Ctx, tpidrro) as u64;

/// System registers the context holds (front-end encoding, AArch64 for now).
pub const SYS_TPIDR_EL0: u32 = 0x5e82;
pub const SYS_TPIDRRO_EL0: u32 = 0x5e83;

/// Byte offset of a guest location in the context.
pub const fn loc_off(l: Loc) -> u64 {
    (match l {
        Loc::X(n) => offset_of!(Ctx, x) + 8 * n as usize,
        Loc::Sp => offset_of!(Ctx, sp),
        Loc::N => offset_of!(Ctx, n),
        Loc::Z => offset_of!(Ctx, z),
        Loc::C => offset_of!(Ctx, c),
        Loc::V => offset_of!(Ctx, v),
    }) as u64
}

impl Ctx {
    pub fn get(&self, l: Loc) -> u64 {
        match l {
            Loc::X(n) => self.x[n as usize],
            Loc::Sp => self.sp,
            Loc::N => self.n as u64,
            Loc::Z => self.z as u64,
            Loc::C => self.c as u64,
            Loc::V => self.v as u64,
        }
    }

    /// Flags take the low bit of `v`.
    pub fn set(&mut self, l: Loc, v: u64) {
        match l {
            Loc::X(n) => self.x[n as usize] = v,
            Loc::Sp => self.sp = v,
            Loc::N => self.n = (v & 1) as u8,
            Loc::Z => self.z = (v & 1) as u8,
            Loc::C => self.c = (v & 1) as u8,
            Loc::V => self.v = (v & 1) as u8,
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
        assert_eq!(std::mem::size_of::<Ctx>(), 288);
    }
}
