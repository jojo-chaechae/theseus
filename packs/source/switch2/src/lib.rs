//! The `switch2` source platform pack's loader: `.nup` title containers (the Eglantine/Eden NUP
//! layout, decrypted: no keys). The NSO executables and their place in the guest address space
//! are shared with `switch1` and live in the `horizon` crate.

pub mod nup;
pub mod title;

pub use horizon::nso;
pub use horizon::{Error, Result};

pub(crate) use horizon::err;
