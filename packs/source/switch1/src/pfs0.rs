//! PFS0 (partition file system): the NSP container and an NCA's ExeFS.

use crate::{Result, err, u32le, u64le};

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    /// From the start of the PFS0.
    pub offset: u64,
    pub size: u64,
}

/// Parse the header; `read(offset, len)` reads from the start of the PFS0.
pub fn entries(read: &mut dyn FnMut(u64, usize) -> Result<Vec<u8>>) -> Result<Vec<Entry>> {
    let h = read(0, 16)?;
    if &h[..4] != b"PFS0" {
        return err("not a PFS0 container");
    }
    let (n, strsz) = (u32le(&h, 4) as usize, u32le(&h, 8) as usize);
    if n > 0x10000 || strsz > 0x100000 {
        return err("PFS0 header out of range");
    }
    let t = read(16, n * 0x18 + strsz)?;
    let strs = &t[n * 0x18..];
    let data = 16 + (n * 0x18 + strsz) as u64;
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let e = &t[i * 0x18..];
        let so = u32le(e, 0x10) as usize;
        let name = strs
            .get(so..)
            .and_then(|s| s.split(|&c| c == 0).next())
            .ok_or_else(|| crate::Error("PFS0 name out of range".into()))?;
        v.push(Entry {
            name: String::from_utf8_lossy(name).into_owned(),
            offset: data + u64le(e, 0),
            size: u64le(e, 8),
        });
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_files() {
        let mut b = b"PFS0".to_vec();
        b.extend(2u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        for (off, size, so) in [(0u64, 3u64, 0u32), (3, 2, 2)] {
            b.extend(off.to_le_bytes());
            b.extend(size.to_le_bytes());
            b.extend(so.to_le_bytes());
            b.extend(0u32.to_le_bytes());
        }
        b.extend(b"a\0bc\0\0\0\0");
        b.extend(b"xyzuv");
        let e = entries(&mut |o, n| Ok(b[o as usize..o as usize + n].to_vec())).unwrap();
        assert_eq!(e[1].name, "bc");
        assert_eq!(&b[e[1].offset as usize..][..2], b"uv");
    }
}
