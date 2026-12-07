//! The `switch1` source platform pack's loader: title containers (NSP, the NCAs in it, their
//! ExeFS and RomFS), the NSO executables and their place in the guest address space, as an
//! [`image::Image`].
//!
//! Dumps, firmware and keys are read in place. What is read is written only where the builder
//! asks: the guest image, the RomFS image and the shared fonts, into its work directory.

pub mod crypto;
pub mod fonts;
pub mod keys;
pub mod nca;
pub mod nso;
pub mod pfs0;
pub mod romfs;
pub mod surface;
pub mod title;

use std::fmt;

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(Error(s.into()))
}

pub(crate) fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

pub(crate) fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub(crate) fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
