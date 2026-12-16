//! NSO executables: three segments (text, rodata, data) plus bss, optionally LZ4-compressed.

use crate::{Result, err, u32le};
use sha2::{Digest, Sha256};

pub struct Nso {
    pub name: String,
    pub build_id: [u8; 32],
    /// (offset from the module base, bytes) for text, rodata and data.
    pub segments: [(u64, Vec<u8>); 3],
    pub bss_size: u64,
}

impl Nso {
    pub fn parse(name: &str, b: &[u8]) -> Result<Nso> {
        if b.len() < 0x100 || &b[..4] != b"NSO0" {
            return err(format!("{name}: not an NSO"));
        }
        let flags = u32le(b, 0xc);
        let mut segments: [(u64, Vec<u8>); 3] = Default::default();
        for (i, seg) in segments.iter_mut().enumerate() {
            let h = 0x10 + i * 0x10;
            let (file_off, mem_off, size) = (u32le(b, h) as usize, u32le(b, h + 4) as u64, u32le(b, h + 8) as usize);
            let csize = u32le(b, 0x60 + i * 4) as usize;
            let stored = if flags & (1 << i) != 0 { csize } else { size };
            let Some(src) = b.get(file_off..file_off + stored) else {
                return err(format!("{name}: segment {i} out of the file"));
            };
            let data = if flags & (1 << i) == 0 {
                src.to_vec()
            } else if flags & ZBIC_FLAG != 0 {
                crate::zstd::decompress(crate::zstd::Dialect::Zbic, src, size)
                    .map_err(|e| crate::Error(format!("{name}: segment {i}: ZBIC: {e}")))?
            } else {
                lz4_block(src, size).map_err(|e| crate::Error(format!("{name}: segment {i}: {}", e.0)))?
            };
            // The header holds each segment's SHA-256, of the decompressed bytes.
            if Sha256::digest(&data)[..] != b[0xa0 + i * 0x20..0xc0 + i * 0x20] {
                return err(format!("{name}: segment {i} fails its SHA-256"));
            }
            *seg = (mem_off, data);
        }
        Ok(Nso {
            name: name.to_string(),
            build_id: b[0x40..0x60].try_into().unwrap(),
            segments,
            bss_size: u32le(b, 0x3c) as u64,
        })
    }

    /// Bytes the module occupies from its base: the data segment plus bss, page-aligned.
    pub fn size(&self) -> u64 {
        let (off, d) = &self.segments[2];
        (off + d.len() as u64 + self.bss_size).next_multiple_of(0x1000)
    }
}

/// NSO header flags bit 7: the compressed segments are ZBIC (zstd frames whose magic number is
/// "ZBIC" in place of zstd's), as Switch 2 titles use.
const ZBIC_FLAG: u32 = 1 << 7;

/// LZ4 block format, decompressed to exactly `out_len` bytes.
pub fn lz4_block(src: &[u8], out_len: usize) -> Result<Vec<u8>> {
    let bad = || crate::Error("corrupt LZ4 block".into());
    let mut out = Vec::with_capacity(out_len);
    let mut i = 0;
    let len = |i: &mut usize, mut n: usize| -> Result<usize> {
        if n == 15 {
            loop {
                let b = *src.get(*i).ok_or_else(bad)?;
                *i += 1;
                n += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        Ok(n)
    };
    while i < src.len() {
        let tok = src[i];
        i += 1;
        let lit = len(&mut i, (tok >> 4) as usize)?;
        out.extend_from_slice(src.get(i..i + lit).ok_or_else(bad)?);
        i += lit;
        if i == src.len() {
            break;
        }
        let off = u16::from_le_bytes([*src.get(i).ok_or_else(bad)?, *src.get(i + 1).ok_or_else(bad)?]) as usize;
        i += 2;
        let m = len(&mut i, (tok & 15) as usize)? + 4;
        if off == 0 || off > out.len() {
            return Err(bad());
        }
        let start = out.len() - off;
        for k in 0..m {
            out.push(out[start + k]);
        }
    }
    if out.len() != out_len {
        return err(format!("LZ4 block gave {} bytes, expected {out_len}", out.len()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_literals_and_overlapping_match() {
        // "abc" then a match of 9 at offset 3 ("abcabcabc"), then the literal "xyz!x" (end).
        let src = [0x35, b'a', b'b', b'c', 3, 0, 0x50, b'x', b'y', b'z', b'!', b'x'];
        assert_eq!(lz4_block(&src, 17).unwrap(), b"abcabcabcabcxyz!x");
        assert!(lz4_block(&src, 16).is_err());
        assert!(lz4_block(&[0x0f, 9, 0], 4).is_err());
    }
}
