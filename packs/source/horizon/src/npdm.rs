//! `main.npdm`: the program's metadata. Only the META header the loader and runtime read is parsed
//! here.

use crate::{Result, err, u32le};

/// The parts of `main.npdm`'s META header the runtime needs.
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    pub is_64bit: bool,
    /// 0: 32-bit, 1: 36-bit, 2: 32-bit without the reserved region, 3: 39-bit.
    pub address_space: u8,
    pub main_thread_priority: u8,
    pub main_thread_core: u8,
    pub main_thread_stack_size: u32,
    pub system_resource_size: u32,
}

impl Meta {
    pub fn parse(npdm: &[u8]) -> Result<Meta> {
        if npdm.len() < 0x80 || &npdm[..4] != b"META" {
            return err("main.npdm: no META header");
        }
        let flags = npdm[0xc];
        Ok(Meta {
            is_64bit: flags & 1 != 0,
            address_space: (flags >> 1) & 7,
            main_thread_priority: npdm[0xe],
            main_thread_core: npdm[0xf],
            main_thread_stack_size: u32le(npdm, 0x1c),
            system_resource_size: u32le(npdm, 0x14),
        })
    }
}
