//! The `switch1` source platform pack's loader: title containers (NSP, the NCAs in it, their
//! ExeFS and RomFS). The NSO executables and their place in the guest address space are shared
//! with `switch2` and live in the `horizon` crate; they are re-exported here.
//!
//! Dumps, firmware and keys are read in place. What is read is written only where the builder
//! asks: the guest image, the RomFS image and the shared fonts, into its work directory.

pub mod crypto;
pub mod fonts;
pub mod keys;
pub mod nca;
pub mod pfs0;
pub mod romfs;
pub mod sysdata;
pub mod title;

pub use horizon::nso;
pub use horizon::{Error, Result};

pub(crate) use horizon::err;

pub(crate) fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub(crate) fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
