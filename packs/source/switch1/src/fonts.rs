//! The system's shared fonts, from the console's system data archives (FontStandard and the
//! others), as the "pl:u" service's shared memory holds them: for each font type in order
//! (standard, Chinese simplified, its extension, Chinese traditional, Korean, Nintendo extension),
//! an 8-byte header (magic, obfuscated size) and the TrueType data.
//!
//! The archives store each font as a BFTTF: the same header and the data, every 32-bit word
//! XORed with a fixed key.

use crate::keys::Keys;
use crate::nca::{ContentType, Nca, Slice};
use crate::romfs::RomFs;
use crate::{Result, err, u32le};
use std::path::Path;

const MAGIC: u32 = 0x1802_9a7f;
const KEY: u32 = 0x0618_6249;
/// The size field in memory: big-endian, XORed with this.
const SIZE_KEY: u32 = 0x4962_1806;

/// (font type, program id of its archive, file name part that picks it among the archive's).
const FONTS: [(u32, u64, &str); 6] = [
    (0, 0x0100_0000_0000_0811, "std"),
    (1, 0x0100_0000_0000_0814, "org_zh-cn"),
    (2, 0x0100_0000_0000_0814, "ext_zh-cn"),
    (3, 0x0100_0000_0000_0813, "zh-tw"),
    (4, 0x0100_0000_0000_0812, "ko"),
    (5, 0x0100_0000_0000_0810, "nintendo_ext_"),
];

fn decrypt(bfttf: &[u8]) -> Result<Vec<u8>> {
    if bfttf.len() < 8 || !bfttf.len().is_multiple_of(4) || u32le(bfttf, 0) ^ KEY != MAGIC {
        return err("shared font is not a BFTTF");
    }
    let mut v = Vec::with_capacity(bfttf.len() - 8);
    for w in bfttf[8..].chunks_exact(4) {
        v.extend_from_slice(&(u32::from_le_bytes(w.try_into().unwrap()) ^ KEY).to_le_bytes());
    }
    Ok(v)
}

/// The shared font memory image, from a folder of system NCAs (such as an installed firmware's
/// `registered` contents folder).
pub fn image(dir: &Path, keys: &Keys) -> Result<Vec<u8>> {
    let mut archives: Vec<(u64, Nca)> = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| crate::Error(format!("{}: {e}", dir.display())))?;
    for e in entries {
        let p = e.map_err(|e| crate::Error(format!("{}: {e}", dir.display())))?.path();
        if p.extension().is_none_or(|x| x != "nca") || !p.is_file() {
            continue;
        }
        // Archives this reader cannot open (other key generations, other formats) are not fonts.
        let Ok(nca) = Nca::open(Slice::open(&p)?, keys, &[]) else { continue };
        if nca.content_type == ContentType::Data && FONTS.iter().any(|f| f.1 == nca.program_id) {
            archives.retain(|(id, _)| *id != nca.program_id);
            archives.push((nca.program_id, nca));
        }
    }
    let mut out = Vec::new();
    let mut romfs: Vec<(u64, RomFs)> = Vec::new();
    for (id, nca) in archives {
        romfs.push((id, RomFs::of_nca(nca)?));
    }
    for (ty, id, part) in FONTS {
        let Some((_, r)) = romfs.iter_mut().find(|(i, _)| *i == id) else {
            return err(format!("{}: no shared font archive {id:016x}", dir.display()));
        };
        let files = r.files()?;
        let Some((_, off, size)) = files.iter().find(|(n, _, _)| n.ends_with(".bfttf") && n.contains(part)) else {
            return err(format!("shared font archive {id:016x} has no font for type {ty}"));
        };
        let ttf = decrypt(&r.read(*off, *size as usize)?)?;
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.extend_from_slice(&(ttf.len() as u32 ^ SIZE_KEY).to_be_bytes());
        out.extend_from_slice(&ttf);
    }
    Ok(out)
}
