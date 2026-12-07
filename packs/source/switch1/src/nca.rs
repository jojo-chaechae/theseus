//! NCA content archives (version 3): header decryption, key selection (key area or title key) and
//! reading decrypted section bytes.

use crate::crypto::{ctr_apply, ecb_decrypt, xts_decrypt};
use crate::keys::Keys;
use crate::{Result, err, u32le, u64le};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// A byte range of a file, read in place.
pub struct Slice {
    path: PathBuf,
    file: File,
    pub base: u64,
    pub len: u64,
}

impl Slice {
    pub fn open(path: &Path) -> Result<Slice> {
        let file = File::open(path).map_err(|e| crate::Error(format!("{}: {e}", path.display())))?;
        let len = file.metadata().map_err(|e| crate::Error(format!("{}: {e}", path.display())))?.len();
        Ok(Slice { path: path.to_path_buf(), file, base: 0, len })
    }

    pub fn sub(&self, off: u64, len: u64) -> Result<Slice> {
        if off.checked_add(len).is_none_or(|e| e > self.len) {
            return err(format!("{}: range {off:#x}+{len:#x} out of bounds", self.path.display()));
        }
        let file = self.file.try_clone().map_err(|e| crate::Error(format!("{}: {e}", self.path.display())))?;
        Ok(Slice { path: self.path.clone(), file, base: self.base + off, len })
    }

    pub fn read(&mut self, off: u64, n: usize) -> Result<Vec<u8>> {
        if off.checked_add(n as u64).is_none_or(|e| e > self.len) {
            return err(format!("{}: read {off:#x}+{n:#x} out of bounds", self.path.display()));
        }
        let mut v = vec![0; n];
        let io = |e: std::io::Error| crate::Error(format!("{}: {e}", self.path.display()));
        self.file.seek(SeekFrom::Start(self.base + off)).map_err(io)?;
        self.file.read_exact(&mut v).map_err(io)?;
        Ok(v)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentType {
    Program,
    Meta,
    Control,
    Manual,
    Data,
    PublicData,
    Other(u8),
}

pub struct Section {
    pub start: u64,
    pub end: u64,
    pub fs_header: Vec<u8>,
}

impl Section {
    pub fn fs_type(&self) -> u8 {
        self.fs_header[2]
    }
    pub fn hash_type(&self) -> u8 {
        self.fs_header[3]
    }
    pub fn encryption(&self) -> u8 {
        self.fs_header[4]
    }
}

pub struct Nca {
    src: Slice,
    pub content_type: ContentType,
    pub program_id: u64,
    pub key_generation: u8,
    pub rights_id: [u8; 16],
    pub sections: Vec<Option<Section>>,
    ctr_key: Option<[u8; 16]>,
}

impl Nca {
    /// Open an NCA. `tickets` maps rights IDs to the encrypted title keys of the tickets at hand.
    pub fn open(mut src: Slice, keys: &Keys, tickets: &[([u8; 16], [u8; 16])]) -> Result<Nca> {
        let mut h = src.read(0, 0xc00)?;
        xts_decrypt(&keys.get("header_key")?, &mut h, 0x200, 0);
        if &h[0x200..0x204] != b"NCA3" {
            let m = String::from_utf8_lossy(&h[0x200..0x204]).into_owned();
            return err(format!("NCA magic {m:?}: only NCA3 is supported (or header_key is wrong)"));
        }
        let content_type = match h[0x205] {
            0 => ContentType::Program,
            1 => ContentType::Meta,
            2 => ContentType::Control,
            3 => ContentType::Manual,
            4 => ContentType::Data,
            5 => ContentType::PublicData,
            x => ContentType::Other(x),
        };
        let g = h[0x206].max(h[0x220]);
        let key_generation = g.saturating_sub(1);
        let rights_id: [u8; 16] = h[0x230..0x240].try_into().unwrap();
        let mut sections = Vec::new();
        for i in 0..4 {
            let (s, e) = (u32le(&h, 0x240 + i * 0x10) as u64, u32le(&h, 0x244 + i * 0x10) as u64);
            sections.push((e > s).then(|| Section {
                start: s * 0x200,
                end: e * 0x200,
                fs_header: h[0x400 + i * 0x200..0x600 + i * 0x200].to_vec(),
            }));
        }
        let ctr_key = if rights_id != [0; 16] {
            match tickets.iter().find(|(r, _)| *r == rights_id).map(|(_, k)| *k) {
                Some(mut k) => {
                    ecb_decrypt(&keys.generation("titlekek", key_generation)?, &mut k);
                    Some(k)
                }
                None => None,
            }
        } else {
            let kind = match h[0x207] {
                0 => "application",
                1 => "ocean",
                2 => "system",
                x => return err(format!("NCA key area encryption index {x}")),
            };
            let mut area = h[0x300..0x340].to_vec();
            ecb_decrypt(&keys.generation(&format!("key_area_key_{kind}"), key_generation)?, &mut area);
            Some(area[0x20..0x30].try_into().unwrap())
        };
        Ok(Nca { src, content_type, program_id: u64le(&h, 0x210), key_generation, rights_id, sections, ctr_key })
    }

    fn section(&self, idx: usize, off: u64, n: usize) -> Result<&Section> {
        let Some(s) = self.sections.get(idx).and_then(|s| s.as_ref()) else {
            return err(format!("NCA has no section {idx}"));
        };
        if off + n as u64 > s.end - s.start {
            return err(format!("NCA section {idx}: read {off:#x}+{n:#x} past its end"));
        }
        Ok(s)
    }

    /// The section's counter high half (fs header 0x140: generation, then secure value).
    pub fn counter_upper(&self, idx: usize) -> Result<u64> {
        Ok(u64le(&self.section(idx, 0, 0)?.fs_header, 0x140))
    }

    /// Bytes of section `idx` at `off` from its start, as stored.
    pub fn read_raw(&mut self, idx: usize, off: u64, n: usize) -> Result<Vec<u8>> {
        let abs = self.section(idx, off, n)?.start + off;
        self.src.read(abs, n)
    }

    /// Bytes of section `idx` at `off` decrypted with AES-CTR, counter high half `upper`.
    pub fn read_ctr(&mut self, idx: usize, off: u64, n: usize, upper: u64) -> Result<Vec<u8>> {
        let abs = self.section(idx, off, n)?.start + off;
        let Some(key) = self.ctr_key else {
            return err("NCA has a rights ID but no ticket was found for it");
        };
        let a = abs & !15;
        let pad = (abs - a) as usize;
        let mut v = self.src.read(a, (pad + n).next_multiple_of(16))?;
        ctr_apply(&key, upper, a, &mut v);
        v.drain(..pad);
        v.truncate(n);
        Ok(v)
    }

    /// Decrypted bytes of section `idx` at `off` from its start. An update's patch section
    /// (AES-CTR-extended) reads as plain AES-CTR here, which is right for its tables only.
    pub fn read(&mut self, idx: usize, off: u64, n: usize) -> Result<Vec<u8>> {
        match self.section(idx, off, n)?.encryption() {
            1 => self.read_raw(idx, off, n),
            3 | 4 => {
                let upper = self.counter_upper(idx)?;
                self.read_ctr(idx, off, n, upper)
            }
            x => err(format!("NCA section {idx}: encryption type {x} is not supported")),
        }
    }

    /// The PFS0 inside section `idx` (hierarchical SHA-256 hashed), as offset and size within it.
    pub fn pfs0_region(&self, idx: usize) -> Result<(u64, u64)> {
        let Some(s) = self.sections.get(idx).and_then(|s| s.as_ref()) else {
            return err(format!("NCA has no section {idx}"));
        };
        if s.fs_type() != 1 || s.hash_type() != 2 {
            return err(format!(
                "NCA section {idx} is not a PFS0 (fs type {}, hash type {})",
                s.fs_type(),
                s.hash_type()
            ));
        }
        Ok((u64le(&s.fs_header, 0x40), u64le(&s.fs_header, 0x48)))
    }

    /// Files of the PFS0 in section `idx`, and a reader for them.
    pub fn pfs0_files(&mut self, idx: usize) -> Result<Vec<(String, Vec<u8>)>> {
        let (po, ps) = self.pfs0_region(idx)?;
        let entries = crate::pfs0::entries(&mut |o, n| {
            if o + n as u64 > ps {
                return err("PFS0 read past its region");
            }
            self.read(idx, po + o, n)
        })?;
        let mut v = Vec::new();
        for e in entries {
            v.push((e.name.clone(), self.read(idx, po + e.offset, e.size as usize)?));
        }
        Ok(v)
    }
}

/// The encrypted title key in a ticket, if it is a common (not console-personalized) one.
pub fn ticket_title_key(tik: &[u8]) -> Result<([u8; 16], [u8; 16])> {
    let sig = match u32le(tik, 0) {
        0x10000 | 0x10003 => 0x200 + 0x3c,
        0x10001 | 0x10004 => 0x100 + 0x3c,
        0x10002 | 0x10005 => 0x3c + 0x40,
        x => return err(format!("ticket signature type {x:#x}")),
    };
    let d = &tik[4 + sig..];
    if d.len() < 0x180 {
        return err("ticket too short");
    }
    if d[0x141] != 0 {
        return err(
            "personalized ticket: its title key is encrypted for one console; dump the title with a common ticket",
        );
    }
    Ok((d[0x40..0x50].try_into().unwrap(), d[0x160..0x170].try_into().unwrap()))
}
