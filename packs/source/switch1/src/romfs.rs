//! A title's RomFS as one decrypted image: the program NCA's RomFS section, with an update's
//! patch applied. A patch (BKTR) section holds new data encrypted with AES-CTR whose counter
//! generation changes per range (the AES-CTR-extended table), and an indirect table that maps
//! each range of the patched section to the base section or to the patch data. Both tables are
//! bucket trees.

use crate::keys::Keys;
use crate::nca::Nca;
use crate::{Result, err, u32le, u64le};
use std::io::Write;
use std::path::Path;

const NODE_SIZE: usize = 0x4000;

/// The entries of a bucket tree (`table`: its node storage, then its entry sets), each with its
/// start offset, and the tree's end offset.
fn bucket_entries(table: &[u8], header: &[u8], entry_size: usize) -> Result<(Vec<Vec<u8>>, u64)> {
    if &header[0..4] != b"BKTR" {
        return err("patch table without a BKTR header");
    }
    let count = u32le(header, 8) as usize;
    if count == 0 {
        return Ok((Vec::new(), 0));
    }
    let per_set = (NODE_SIZE - 16) / entry_size;
    let sets = count.div_ceil(per_set);
    let offsets_per_node = (NODE_SIZE - 16) / 8;
    let l2 = if sets <= offsets_per_node { 0 } else { sets.div_ceil(offsets_per_node) };
    let node_storage = (1 + l2) * NODE_SIZE;
    if table.len() < node_storage + sets * NODE_SIZE {
        return err("patch table shorter than its entry count says");
    }
    let end = u64le(table, 8); // the L1 node header's offset: the tree's end offset
    let mut v = Vec::with_capacity(count);
    for set in 0..sets {
        let base = node_storage + set * NODE_SIZE;
        let n = u32le(table, base + 4) as usize;
        if n > per_set {
            return err("patch table entry set overflows its node");
        }
        for i in 0..n {
            let o = base + 16 + i * entry_size;
            v.push(table[o..o + entry_size].to_vec());
        }
    }
    if v.len() != count {
        return err(format!("patch table has {} entries, its header says {count}", v.len()));
    }
    Ok((v, end))
}

/// The first section of an NCA that is a RomFS with an integrity hash tree.
fn romfs_section(nca: &Nca) -> Result<usize> {
    for (i, s) in nca.sections.iter().enumerate() {
        if let Some(s) = s
            && s.fs_type() == 0
            && s.hash_type() == 3
        {
            return Ok(i);
        }
    }
    err("program NCA has no RomFS section")
}

/// Where the RomFS is in its section: the last level of the integrity (IVFC) hash tree.
fn romfs_region(nca: &Nca, idx: usize) -> Result<(u64, u64)> {
    let h = &nca.sections[idx].as_ref().unwrap().fs_header;
    if &h[8..12] != b"IVFC" {
        return err("RomFS section without an IVFC hash tree");
    }
    Ok((u64le(h, 0x90), u64le(h, 0x98)))
}

struct Patch {
    nca: Nca,
    idx: usize,
    upper: u64,
    /// (virtual offset, physical offset, storage: 0 base, 1 patch data); ends at `end`.
    indirect: Vec<(u64, u64, u32)>,
    end: u64,
    /// (patch data offset, encrypted, counter generation); ends at `data_end`, where the indirect
    /// table starts.
    ctr_ex: Vec<(u64, bool, u32)>,
    data_end: u64,
}

impl Patch {
    fn open(mut nca: Nca, idx: usize) -> Result<Patch> {
        let h = nca.sections[idx].as_ref().unwrap().fs_header.clone();
        let (ind_off, ind_size) = (u64le(&h, 0x100), u64le(&h, 0x108));
        let (ex_off, ex_size) = (u64le(&h, 0x120), u64le(&h, 0x128));
        if ind_size == 0 || ex_size == 0 || ind_off + ind_size > ex_off {
            return err("update RomFS section without a usable patch table");
        }
        let upper = nca.counter_upper(idx)?;
        let ex_table = nca.read(idx, ex_off, ex_size.next_multiple_of(0x200) as usize)?;
        let (ex, data_end) = bucket_entries(&ex_table, &h[0x130..0x140], 0x10)?;
        // The table covers the patch data up to the indirect table; some updates' tables run on
        // over the indirect and AES-CTR-extended tables, which are read on their own (plain
        // AES-CTR with the section's counter), so the patch data ends there.
        let data_end = data_end.min(ind_off);
        let ctr_ex = ex.iter().map(|e| (u64le(e, 0), e[8] == 0, u32le(e, 12))).collect();
        let mut p = Patch { nca, idx, upper, indirect: Vec::new(), end: 0, ctr_ex, data_end };
        let ind_table = p.nca.read(idx, ind_off, ind_size as usize)?;
        let (ind, end) = bucket_entries(&ind_table, &h[0x110..0x120], 0x14)?;
        p.indirect = ind.iter().map(|e| (u64le(e, 0), u64le(e, 8), u32le(e, 16))).collect();
        p.end = end;
        Ok(p)
    }

    /// Decrypted patch data.
    fn data(&mut self, off: u64, n: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(n);
        let mut cur = off;
        let stop = off + n as u64;
        if stop > self.data_end {
            return err("read past the patch data");
        }
        while cur < stop {
            let i = self.ctr_ex.partition_point(|e| e.0 <= cur) - 1;
            let (start, enc, generation) = self.ctr_ex[i];
            let next = self.ctr_ex.get(i + 1).map_or(self.data_end, |e| e.0);
            debug_assert!(start <= cur);
            let len = (next.min(stop) - cur) as usize;
            let v = if enc {
                let upper = (self.upper & !0xffff_ffff) | generation as u64;
                self.nca.read_ctr(self.idx, cur, len, upper)?
            } else {
                self.nca.read_raw(self.idx, cur, len)?
            };
            out.extend_from_slice(&v);
            cur += len as u64;
        }
        Ok(out)
    }
}

/// A title's RomFS, read in place.
pub struct RomFs {
    base: Option<(Nca, usize)>,
    patch: Option<Patch>,
    /// The RomFS within its (patched) section.
    pub offset: u64,
    pub size: u64,
}

impl RomFs {
    pub fn open(base: &Path, update: Option<&Path>, keys: &Keys) -> Result<RomFs> {
        let b = crate::title::program_nca(base, keys)?;
        let bi = romfs_section(&b)?;
        let Some(u) = update else {
            let (offset, size) = romfs_region(&b, bi)?;
            return Ok(RomFs { base: Some((b, bi)), patch: None, offset, size });
        };
        let u = crate::title::program_nca(u, keys)?;
        let ui = romfs_section(&u)?;
        let (offset, size) = romfs_region(&u, ui)?;
        let patch = Patch::open(u, ui)?;
        if offset + size > patch.end {
            return err("update RomFS extends past its patch table");
        }
        Ok(RomFs { base: Some((b, bi)), patch: Some(patch), offset, size })
    }

    /// The RomFS of one NCA (a system data archive, say).
    pub fn of_nca(nca: Nca) -> Result<RomFs> {
        let i = romfs_section(&nca)?;
        let (offset, size) = romfs_region(&nca, i)?;
        Ok(RomFs { base: Some((nca, i)), patch: None, offset, size })
    }

    /// Every file: its path's last component, data offset in the RomFS and size. The file table:
    /// entries {parent, sibling, data offset, size, hash link, name size, name}, 4-byte aligned.
    pub fn files(&mut self) -> Result<Vec<(String, u64, u64)>> {
        let h = self.read(0, 0x50)?;
        parse_file_table(&h, |off, len| self.read(off, len))
    }

    /// Lists every file inside an already-decrypted flat RomFS image on disk (such as `romfs.bin`).
    pub fn files_in_image(f: &mut std::fs::File) -> Result<Vec<(String, u64, u64)>> {
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(0)).map_err(|e| crate::Error(format!("seeking RomFS image: {e}")))?;
        let mut h = [0u8; 0x50];
        f.read_exact(&mut h).map_err(|e| crate::Error(format!("reading RomFS header: {e}")))?;
        parse_file_table(&h, |off, len| {
            f.seek(SeekFrom::Start(off)).map_err(|e| crate::Error(format!("seeking RomFS table: {e}")))?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf).map_err(|e| crate::Error(format!("reading RomFS table: {e}")))?;
            Ok(buf)
        })
    }

    /// Bytes of the (patched) section.
    fn section(&mut self, off: u64, n: usize) -> Result<Vec<u8>> {
        let Some(p) = &mut self.patch else {
            let (b, i) = self.base.as_mut().unwrap();
            return b.read(*i, off, n);
        };
        let mut out = Vec::with_capacity(n);
        let mut cur = off;
        let stop = off + n as u64;
        while cur < stop {
            let i = p.indirect.partition_point(|e| e.0 <= cur);
            if i == 0 {
                return err("patched RomFS read before the first indirect entry");
            }
            let (virt, phys, storage) = p.indirect[i - 1];
            let next = p.indirect.get(i).map_or(p.end, |e| e.0);
            let len = (next.min(stop) - cur) as usize;
            let at = phys + (cur - virt);
            let v = match storage {
                0 => {
                    let (b, bi) = self.base.as_mut().unwrap();
                    b.read(*bi, at, len)?
                }
                1 => p.data(at, len)?,
                x => return err(format!("indirect table refers to storage {x}")),
            };
            out.extend_from_slice(&v);
            cur += len as u64;
        }
        Ok(out)
    }

    /// RomFS bytes at `off`.
    pub fn read(&mut self, off: u64, n: usize) -> Result<Vec<u8>> {
        if off + n as u64 > self.size {
            return err(format!("RomFS read {off:#x}+{n:#x} past its end ({:#x})", self.size));
        }
        self.section(self.offset + off, n)
    }

    /// Write the whole RomFS to `out`.
    pub fn write(&mut self, out: &mut dyn Write) -> Result<()> {
        const CHUNK: u64 = 8 << 20;
        let mut off = 0;
        while off < self.size {
            let n = CHUNK.min(self.size - off) as usize;
            let v = self.read(off, n)?;
            out.write_all(&v).map_err(|e| crate::Error(format!("writing the RomFS: {e}")))?;
            off += n as u64;
        }
        Ok(())
    }
}

fn parse_file_table(
    h: &[u8],
    mut read_at: impl FnMut(u64, usize) -> Result<Vec<u8>>,
) -> Result<Vec<(String, u64, u64)>> {
    if h.len() < 0x50 || u64le(h, 0) != 0x50 {
        return err("RomFS header size is not 0x50");
    }
    let (meta_off, meta_size, data_off) = (u64le(h, 0x38), u64le(h, 0x40), u64le(h, 0x48));
    let t = read_at(meta_off, meta_size as usize)?;
    let mut v = Vec::new();
    let mut at = 0;
    while at + 0x20 <= t.len() {
        let name_size = u32le(&t, at + 0x1c) as usize;
        let Some(name) = t.get(at + 0x20..at + 0x20 + name_size) else {
            return err("RomFS file entry past the end of its table");
        };
        v.push((String::from_utf8_lossy(name).into_owned(), data_off + u64le(&t, at + 8), u64le(&t, at + 0x10)));
        at += (0x20 + name_size).next_multiple_of(4);
    }
    Ok(v)
}
