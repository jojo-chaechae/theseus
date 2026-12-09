//! System data archives a title may open by data id (`OpenDataStorageByDataId`), as RomFS images
//! written as `sysdata-<data id>.bin` next to the guest image; the runtime serves them as it
//! serves the title's own RomFS.
//!
//! The word filter's list (0x0100000000000823) is not in every firmware dump, so it is made here:
//! the archive's file names, and a list that holds no words, follow Eden
//! (`file_sys/system_archive/ng_word.cpp`; THIRD_PARTY.md). A name is never rejected.

use crate::{Result, err};
use std::path::Path;

/// A system data archive's files: name and contents.
type Files = Vec<(String, Vec<u8>)>;

/// (data id, the archive's files) for each archive made.
fn archives() -> Vec<(u64, Files)> {
    // The empty list: a gzip stream (named "acraw") that deserializes to no words.
    const NO_WORDS: [u8; 0x2c] = [
        0x1f, 0x8b, 0x08, 0x08, 0xd5, 0x2c, 0x09, 0x5c, 0x04, 0x00, 0x61, 0x63, 0x72, 0x61, 0x77, 0x00, 0xed, 0xc1,
        0x01, 0x0d, 0x00, 0x00, 0x00, 0xc2, 0x20, 0xfb, 0xa7, 0xb6, 0xc7, 0x07, 0x0c, 0x00, 0x00, 0x00, 0xc8, 0x3b,
        0x11, 0x00, 0x1c, 0xc7, 0x00, 0x10, 0x00, 0x00,
    ];
    let mut files = Vec::new();
    let mut add = |n: String| files.push((n, NO_WORDS.to_vec()));
    for i in 0..0x10 {
        add(format!("ac_{i}_b1_nx"));
        add(format!("ac_{i}_b2_nx"));
        add(format!("ac_{i}_not_b_nx"));
    }
    add("ac_common_b1_nx".into());
    add("ac_common_b2_nx".into());
    add("ac_common_not_b_nx".into());
    files.push(("version.dat".into(), vec![0, 0, 0, 0x1a]));
    vec![(0x0100_0000_0000_0823, files)]
}

/// Writes the archives to `work` (only when they are not there yet or differ).
pub fn write(work: &Path) -> Result<()> {
    for (id, files) in archives() {
        let out = work.join(format!("sysdata-{id:016x}.bin"));
        let img = romfs_image(&files)?;
        if std::fs::read(&out).is_ok_and(|b| b == img) {
            continue;
        }
        std::fs::write(&out, img).map_err(|e| crate::Error(format!("{}: {e}", out.display())))?;
    }
    Ok(())
}

/// The hash a RomFS lookup uses for an entry's name under its parent directory.
fn path_hash(parent: u32, name: &[u8]) -> u32 {
    let mut h = parent ^ 123_456_789;
    for &c in name {
        h = h.rotate_right(5) ^ u32::from(c);
    }
    h
}

/// The number of hash table buckets for `n` entries.
fn buckets(n: usize) -> usize {
    if n < 3 {
        return 3;
    }
    if n < 19 {
        return n | 1;
    }
    let mut n = n;
    while [2, 3, 5, 7, 11, 13, 17].iter().any(|&p| n.is_multiple_of(p)) {
        n += 1;
    }
    n
}

/// A RomFS holding `files` in its root directory.
fn romfs_image(files: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
    if files.iter().any(|(n, _)| n.is_empty() || n.contains('/')) {
        return err("RomFS file names must be plain names");
    }
    let put32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    let put64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
    let none = u32::MAX;

    // File entries, in order; their offsets in the table and their data's in the data section.
    let mut offs = Vec::new();
    let mut at = 0u32;
    for (n, _) in files {
        offs.push(at);
        at += (0x20 + n.len()).next_multiple_of(4) as u32;
    }
    let file_meta_size = at as usize;
    let nb = buckets(files.len());
    let mut file_hash = vec![none; nb];
    let mut chain = vec![none; files.len()];
    for (i, (n, _)) in files.iter().enumerate() {
        let b = path_hash(0, n.as_bytes()) as usize % nb;
        chain[i] = file_hash[b];
        file_hash[b] = offs[i];
    }
    let mut file_meta = Vec::new();
    let mut data = Vec::new();
    for (i, (n, d)) in files.iter().enumerate() {
        put32(&mut file_meta, 0); // parent: the root
        put32(&mut file_meta, offs.get(i + 1).copied().unwrap_or(none)); // sibling
        data.resize(data.len().next_multiple_of(0x10), 0);
        put64(&mut file_meta, data.len() as u64);
        put64(&mut file_meta, d.len() as u64);
        put32(&mut file_meta, chain[i]);
        put32(&mut file_meta, n.len() as u32);
        file_meta.extend_from_slice(n.as_bytes());
        file_meta.resize(file_meta.len().next_multiple_of(4), 0);
        data.extend_from_slice(d);
    }
    debug_assert_eq!(file_meta.len(), file_meta_size);

    // The root directory.
    let mut dir_meta = Vec::new();
    put32(&mut dir_meta, 0); // parent
    put32(&mut dir_meta, none); // sibling
    put32(&mut dir_meta, none); // first child directory
    put32(&mut dir_meta, offs.first().copied().unwrap_or(none)); // first file
    put32(&mut dir_meta, none); // next in hash chain
    put32(&mut dir_meta, 0); // name size
    let mut dir_hash = vec![none; 3];
    dir_hash[path_hash(0, b"") as usize % 3] = 0;

    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (dir_hash, file_hash) = (words(&dir_hash), words(&file_hash));
    let mut off = 0x50u64;
    let mut place = |len: usize| {
        let o = off;
        off += len as u64;
        o
    };
    let dir_hash_off = place(dir_hash.len());
    let dir_meta_off = place(dir_meta.len());
    let file_hash_off = place(file_hash.len());
    let file_meta_off = place(file_meta.len());
    let data_off = off.next_multiple_of(0x200);

    let mut out = Vec::new();
    for x in [
        0x50,
        dir_hash_off,
        dir_hash.len() as u64,
        dir_meta_off,
        dir_meta.len() as u64,
        file_hash_off,
        file_hash.len() as u64,
        file_meta_off,
        file_meta.len() as u64,
        data_off,
    ] {
        put64(&mut out, x);
    }
    for part in [&dir_hash, &dir_meta, &file_hash, &file_meta] {
        out.extend_from_slice(part);
    }
    out.resize(data_off as usize, 0);
    out.extend_from_slice(&data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reader the title's own RomFS goes through finds every file made here.
    #[test]
    fn image_is_a_romfs() {
        let files = &archives()[0].1;
        let img = romfs_image(files).unwrap();
        let u64at = |o: usize| u64::from_le_bytes(img[o..o + 8].try_into().unwrap());
        assert_eq!(u64at(0), 0x50);
        let (meta_off, meta_size, data_off) = (u64at(0x38) as usize, u64at(0x40) as usize, u64at(0x48) as usize);
        let mut at = 0;
        let mut n = 0;
        while at < meta_size {
            let t = &img[meta_off + at..];
            let size = u64::from_le_bytes(t[0x10..0x18].try_into().unwrap()) as usize;
            let off = data_off + u64::from_le_bytes(t[8..0x10].try_into().unwrap()) as usize;
            let name_size = u32::from_le_bytes(t[0x1c..0x20].try_into().unwrap()) as usize;
            let name = std::str::from_utf8(&t[0x20..0x20 + name_size]).unwrap();
            let (want_name, want) = &files[n];
            assert_eq!((name, &img[off..off + size]), (want_name.as_str(), want.as_slice()));
            at += (0x20 + name_size).next_multiple_of(4);
            n += 1;
        }
        assert_eq!(n, files.len());
    }
}
