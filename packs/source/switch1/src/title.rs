//! A title's code: the program NCA's ExeFS from an NSP (the update's, when one is given), and the
//! NSO modules laid out in the guest address space as Horizon's loader does (see `horizon`).

use crate::keys::Keys;
use crate::nca::{ContentType, Nca, Slice, ticket_title_key};
use crate::{Result, err};
use horizon::nso::Nso;
use std::path::Path;

pub use horizon::modules::CODE_BASE;
pub use horizon::npdm::Meta;

pub struct Title {
    pub program_id: u64,
    pub npdm: Vec<u8>,
    /// In load order, with their base addresses.
    pub modules: Vec<(u64, Nso)>,
}

/// The program NCA's ExeFS files from an NSP.
/// Named files, as read from a PFS0.
pub type Files = Vec<(String, Vec<u8>)>;

/// The program NCA in an NSP.
pub fn program_nca(nsp: &Path, keys: &Keys) -> Result<Nca> {
    let mut f = Slice::open(nsp)?;
    let entries = crate::pfs0::entries(&mut |o, n| f.read(o, n))?;
    let mut tickets = Vec::new();
    for e in entries.iter().filter(|e| e.name.ends_with(".tik")) {
        let (key, rights) = ticket_title_key(&f.read(e.offset, e.size as usize)?)?;
        tickets.push((rights, key));
    }
    if entries.iter().any(|e| e.name.ends_with(".ncz")) {
        return err(format!("{}: compressed NCAs (NSZ) are not supported; decompress to NSP first", nsp.display()));
    }
    for e in entries.iter().filter(|e| e.name.ends_with(".nca")) {
        let nca = Nca::open(f.sub(e.offset, e.size)?, keys, &tickets)?;
        if nca.content_type == ContentType::Program {
            return Ok(nca);
        }
    }
    err(format!("{}: no program NCA", nsp.display()))
}

pub fn exefs(nsp: &Path, keys: &Keys) -> Result<(u64, Files)> {
    let mut nca = program_nca(nsp, keys)?;
    Ok((nca.program_id, nca.pfs0_files(0)?))
}

pub fn open(base: &Path, update: Option<&Path>, keys: &Keys) -> Result<Title> {
    let (program_id, files) = exefs(base, keys)?;
    let files = match update {
        Some(u) => {
            let (uid, ufiles) = exefs(u, keys)?;
            if uid != program_id {
                return err(format!("update is for program {uid:016x}, the base is {program_id:016x}"));
            }
            ufiles
        }
        None => files,
    };
    let npdm = files.iter().find(|(n, _)| n == "main.npdm").map(|(_, b)| b.clone());
    let Some(npdm) = npdm else { return err("ExeFS has no main.npdm") };
    let modules = horizon::modules::load(&files)?;
    Ok(Title { program_id, npdm, modules })
}

impl Title {
    pub fn meta(&self) -> Result<Meta> {
        Meta::parse(&self.npdm)
    }

    /// The settings the pack's runtime reads from `theseus_platform_config` (layout in
    /// `runtime/horizon.c`, `Config`).
    pub fn platform_config(&self) -> Result<Vec<u8>> {
        let m = self.meta()?;
        if !m.is_64bit || m.address_space != 3 {
            return err(format!(
                "only 64-bit titles with the 39-bit address space are supported (npdm: 64-bit {}, address space {})",
                m.is_64bit, m.address_space
            ));
        }
        let mut v = b"TSW1".to_vec();
        v.extend(3u32.to_le_bytes());
        v.extend(self.program_id.to_le_bytes());
        v.extend(m.main_thread_stack_size.to_le_bytes());
        v.extend([m.main_thread_priority, m.main_thread_core, m.address_space, m.is_64bit as u8]);
        v.extend(m.system_resource_size.to_le_bytes());
        v.extend(0u32.to_le_bytes());
        v.extend(self.export("nvnBootstrapLoader").unwrap_or(0).to_le_bytes());
        v.extend(self.export_object("nvnPrivate0").unwrap_or(0).to_le_bytes());
        Ok(v)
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

    /// The image to run: the same, with the segments as the loader leaves them (unrelocated);
    /// the title's own rtld relocates them at run time, as on the console.
    pub fn runtime_image(&self) -> image::Image {
        horizon::modules::image(&self.modules, false)
    }
}
