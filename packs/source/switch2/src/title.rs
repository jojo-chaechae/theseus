//! A title's code: the base package's ExeFS from a `.nup`, and the NSO modules laid out in the
//! guest address space as Horizon's loader does (see `horizon`).

use crate::nup::{Names, Nup};
use crate::{Result, err};
use horizon::npdm::Meta;
use horizon::nso::Nso;
use std::path::Path;

pub use horizon::modules::CODE_BASE;

pub struct Title {
    pub program_id: u64,
    pub version: u32,
    pub names: Names,
    pub npdm: Vec<u8>,
    /// In load order, with their base addresses.
    pub modules: Vec<(u64, Nso)>,
}

/// The base package's code from a `.nup`.
pub fn open(path: &Path) -> Result<Title> {
    let mut nup = Nup::open(path)?;
    let (program, exefs) = nup.program()?;
    let package = nup.packages[program].clone();
    let Some(files) = nup.exefs(exefs)? else {
        return err(format!("{}: the ExeFS has no files", path.display()));
    };
    let Some(npdm) = files.iter().find(|(n, _)| n == "main.npdm").map(|(_, b)| b.clone()) else {
        return err(format!("{}: the ExeFS has no main.npdm", path.display()));
    };
    let modules = horizon::modules::load(&files)?;
    Ok(Title { program_id: package.title_id, version: package.version, names: package.names, npdm, modules })
}

impl Title {
    pub fn meta(&self) -> Result<Meta> {
        Meta::parse(&self.npdm)
    }

    /// The address of a function a module exports, the first module in load order winning.
    pub fn export(&self, name: &str) -> Option<u64> {
        horizon::modules::export(&self.modules, name)
    }

    /// The address of a data object a module exports, the first module in load order winning.
    pub fn export_object(&self, name: &str) -> Option<u64> {
        horizon::modules::export_object(&self.modules, name)
    }

    /// The loaded image: see [`horizon::modules::image`].
    pub fn image(&self) -> image::Image {
        horizon::modules::image(&self.modules, true)
    }

    /// The image to run: see [`horizon::modules::image`], unrelocated.
    pub fn runtime_image(&self) -> image::Image {
        horizon::modules::image(&self.modules, false)
    }
}
