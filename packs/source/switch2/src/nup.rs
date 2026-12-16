//! The `.nup` title container: the packages of a title (base, update, add-on) with their ExeFS and
//! RomFS trees in one file, as Eglantine's `nup_container` lays them out (see THIRD_PARTY.md).
//!
//! - Superblock (0x80 bytes, `NUP\x01`): the table of contents' offset, size and SHA-256, the blob
//!   region's offset, the file size and the package count.
//! - Table of contents, checked against its SHA-256: a header, then the package, directory and
//!   file records, the children array of the directory tree and the string pool.
//! - Blob region: the members' extents, raw (codec 0) or zstd (codec 1), 16-byte aligned.
//! - Package meta: TLVs with the title's names. Icons and localized titles are not read.
//!
//! Integers are little-endian. Member files are checked against their SHA-256 when they are read.

use crate::{Result, err};
use horizon::{u16le, u32le, u64le};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 4] = *b"NUP\x01";
const SUPERBLOCK_SIZE: usize = 0x80;
const TOC_HEADER_SIZE: usize = 0x30;
const PACKAGE_SIZE: usize = 0x40;
const DIR_SIZE: usize = 0x18;
const FILE_SIZE: usize = 0x50;
const TOC_MAGIC: u32 = 0x0143_4F54;
const NO_DIR: u32 = u32::MAX;
const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
const FLAG_STANDALONE_UPDATE: u8 = 1;
const MAX_DIR_DEPTH: usize = 128;

const META_TITLE_NAME: u16 = 0x0005;
const META_PUBLISHER: u16 = 0x0006;
const META_SOURCE_DUMP: u16 = 0x0008;
const META_DISPLAY_VERSION: u16 = 0x0004;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Base,
    Update,
    Addon,
}

/// A package's names, from its meta TLVs. Empty when the container has none.
#[derive(Clone, Debug, Default)]
pub struct Names {
    pub title: String,
    pub publisher: String,
    pub display_version: String,
    pub source_dump: String,
}

#[derive(Clone, Debug)]
pub struct Package {
    pub title_id: u64,
    pub version: u32,
    pub kind: Kind,
    pub standalone_update: bool,
    pub names: Names,
    exefs_dir: Option<u32>,
}

struct Dir {
    first_child: usize,
    child_count: usize,
}

struct Member {
    name: String,
    size: u64,
    sha256: [u8; 32],
    extent_offset: u64,
    extent_size: u64,
    codec: u8,
}

/// An open `.nup` file. Reads go to the file; nothing is held but the table of contents.
/// Named files of an ExeFS, in directory order.
pub type Files = Vec<(String, Vec<u8>)>;

pub struct Nup {
    path: PathBuf,
    file: File,
    file_size: u64,
    pub packages: Vec<Package>,
    dirs: Vec<Dir>,
    members: Vec<Member>,
    children: Vec<u32>,
}

fn bad<T>(path: &Path, what: impl std::fmt::Display) -> Result<T> {
    err(format!("{}: {what}", path.display()))
}

impl Nup {
    pub fn open(path: &Path) -> Result<Nup> {
        let file = File::open(path).map_err(|e| horizon::Error(format!("{}: {e}", path.display())))?;
        let file_size = file.metadata().map_err(|e| horizon::Error(format!("{}: {e}", path.display())))?.len();
        let mut nup = Nup {
            path: path.to_path_buf(),
            file,
            file_size,
            packages: Vec::new(),
            dirs: Vec::new(),
            members: Vec::new(),
            children: Vec::new(),
        };
        if file_size < SUPERBLOCK_SIZE as u64 {
            return bad(path, "not a NUP container (shorter than the superblock)");
        }
        let sb = nup.read_range(0, SUPERBLOCK_SIZE as u64)?;
        if sb[..4] != MAGIC {
            return bad(path, "not a NUP container (bad magic)");
        }
        let header_size = u16le(&sb, 4) as usize;
        let toc_offset = u64le(&sb, 8);
        let toc_size = u64le(&sb, 0x10);
        let toc_sha: [u8; 32] = sb[0x18..0x38].try_into().unwrap();
        let blob_offset = u64le(&sb, 0x38);
        let stored_file_size = u64le(&sb, 0x40);
        let package_count = u32le(&sb, 0x48);
        let flags = u32le(&sb, 0x4C);
        if header_size < SUPERBLOCK_SIZE || flags != 0 {
            return bad(path, "NUP superblock has an unknown header size or flags");
        }
        if stored_file_size != file_size
            || toc_offset < SUPERBLOCK_SIZE as u64
            || blob_offset > file_size
            || toc_offset > blob_offset
            || toc_size > blob_offset - toc_offset
            || !blob_offset.is_multiple_of(0x10)
        {
            return bad(path, "NUP superblock is inconsistent with the file");
        }
        let toc = nup.read_range(toc_offset, toc_size)?;
        if Sha256::digest(&toc)[..] != toc_sha {
            return bad(path, "NUP table of contents fails its SHA-256 (the file is corrupt or was modified)");
        }
        if toc.len() < TOC_HEADER_SIZE {
            return bad(path, "NUP table of contents is truncated");
        }
        let magic = u32le(&toc, 0);
        let pc = u32le(&toc, 4) as usize;
        let dc = u64le(&toc, 8);
        let fc = u64le(&toc, 0x10);
        let pool_offset = u64le(&toc, 0x18);
        let pool_size = u64le(&toc, 0x20);
        if magic != TOC_MAGIC || pc == 0 || pc as u32 != package_count {
            return bad(path, "NUP table of contents has a bad header");
        }
        if dc > (toc.len() / DIR_SIZE) as u64 || fc > (toc.len() / FILE_SIZE) as u64 {
            return bad(path, "NUP table of contents has too many records for its size");
        }
        let needed =
            TOC_HEADER_SIZE as u64 + pc as u64 * PACKAGE_SIZE as u64 + dc * DIR_SIZE as u64 + fc * FILE_SIZE as u64;
        if needed > toc.len() as u64
            || pool_offset < needed
            || pool_offset > toc.len() as u64
            || pool_size > toc.len() as u64 - pool_offset
            || !(pool_offset - needed).is_multiple_of(4)
        {
            return bad(path, "NUP table of contents layout is inconsistent");
        }
        let (dc, fc) = (dc as usize, fc as usize);
        let pool = &toc[pool_offset as usize..(pool_offset + pool_size) as usize];
        let name_at = |off: u32, len: u32| -> Result<String> {
            let (s, e) = (off as u64, off as u64 + len as u64);
            if e > pool_size {
                return bad(path, "NUP name is outside the string pool");
            }
            Ok(String::from_utf8_lossy(&pool[s as usize..e as usize]).into_owned())
        };
        let children_bytes = (pool_offset - needed) as usize;
        let mut pos = TOC_HEADER_SIZE;
        let mut raw_packages = Vec::with_capacity(pc);
        for _ in 0..pc {
            let r = &toc[pos..pos + PACKAGE_SIZE];
            pos += PACKAGE_SIZE;
            let (title_id, root_dir, exefs_dir, romfs_dir) = (u64le(r, 0), u32le(r, 8), u32le(r, 0xC), u32le(r, 0x10));
            let (version, kind, pkg_flags) = (u32le(r, 0x14), r[0x18], r[0x19]);
            let (meta_offset, meta_size) = (u64le(r, 0x20), u32le(r, 0x28));
            if kind > 2
                || pkg_flags & !FLAG_STANDALONE_UPDATE != 0
                || root_dir as usize >= dc
                || (exefs_dir != NO_DIR && exefs_dir as usize >= dc)
                || (romfs_dir != NO_DIR && romfs_dir as usize >= dc)
            {
                return bad(path, "NUP package record is invalid");
            }
            let kind = match kind {
                0 => Kind::Base,
                1 => Kind::Update,
                _ => Kind::Addon,
            };
            let meta_at = (meta_size > 0
                && meta_offset != 0
                && meta_offset <= file_size
                && meta_size as u64 <= file_size - meta_offset)
                .then_some((meta_offset, meta_size));
            raw_packages.push((title_id, version, kind, pkg_flags & FLAG_STANDALONE_UPDATE != 0, exefs_dir, meta_at));
        }
        let mut dirs = Vec::with_capacity(dc);
        for _ in 0..dc {
            let r = &toc[pos..pos + DIR_SIZE];
            pos += DIR_SIZE;
            let (name_off, name_len, first, count) = (u32le(r, 0), u32le(r, 4), u32le(r, 8), u32le(r, 0xC));
            if first as u64 + count as u64 > (children_bytes / 4) as u64 {
                return bad(path, "NUP directory record has children outside the children array");
            }
            name_at(name_off, name_len)?;
            dirs.push(Dir { first_child: first as usize, child_count: count as usize });
        }
        let mut members = Vec::with_capacity(fc);
        for _ in 0..fc {
            let r = &toc[pos..pos + FILE_SIZE];
            pos += FILE_SIZE;
            let (name_off, name_len, size) = (u32le(r, 0), u32le(r, 4), u64le(r, 8));
            let (ext_off, ext_size, codec) = (u64le(r, 0x10), u64le(r, 0x18), r[0x40]);
            if codec > CODEC_ZSTD
                || r[0x41] != 0
                || (size == 0 && (ext_off != 0 || ext_size != 0))
                || (size != 0
                    && (ext_size == 0
                        || ext_off < blob_offset
                        || ext_off % 0x10 != 0
                        || ext_off > file_size
                        || ext_size > file_size - ext_off))
            {
                return bad(path, "NUP file record is invalid");
            }
            members.push(Member {
                name: name_at(name_off, name_len)?,
                size,
                sha256: r[0x20..0x40].try_into().unwrap(),
                extent_offset: ext_off,
                extent_size: ext_size,
                codec,
            });
        }
        let children: Vec<u32> = toc[needed as usize..pool_offset as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if children.iter().any(|&c| c as usize >= dc + fc) {
            return bad(path, "NUP directory children refer to records that do not exist");
        }
        nup.dirs = dirs;
        nup.members = members;
        nup.children = children;
        nup.check_tree(path)?;
        for (title_id, version, kind, standalone_update, exefs_dir, meta_at) in raw_packages {
            let names = match meta_at {
                Some((off, size)) => nup.parse_meta(off, size)?,
                None => Names::default(),
            };
            nup.packages.push(Package {
                title_id,
                version,
                kind,
                standalone_update,
                names,
                exefs_dir: (exefs_dir != NO_DIR).then_some(exefs_dir),
            });
        }
        Ok(nup)
    }

    /// Rejects a directory tree with a cycle, or nested deeper than [`MAX_DIR_DEPTH`].
    fn check_tree(&self, path: &Path) -> Result<()> {
        #[derive(Clone, Copy, PartialEq)]
        enum State {
            Unvisited,
            InProgress,
            Done,
        }
        let mut state = vec![State::Unvisited; self.dirs.len()];
        for start in 0..self.dirs.len() {
            if state[start] != State::Unvisited {
                continue;
            }
            state[start] = State::InProgress;
            let mut stack = vec![(start, 0usize)];
            while let Some(&(dir, next)) = stack.last() {
                if next == self.dirs[dir].child_count {
                    state[dir] = State::Done;
                    stack.pop();
                    continue;
                }
                stack.last_mut().unwrap().1 += 1;
                let child = self.children[self.dirs[dir].first_child + next] as usize;
                if child >= self.dirs.len() {
                    continue;
                }
                match state[child] {
                    State::InProgress => return bad(path, "NUP directory tree contains a cycle"),
                    State::Done => {}
                    State::Unvisited => {
                        state[child] = State::InProgress;
                        stack.push((child, 0));
                        if stack.len() > MAX_DIR_DEPTH {
                            return bad(path, "NUP directory tree is nested too deeply");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_meta(&mut self, offset: u64, size: u32) -> Result<Names> {
        let block = self.read_range(offset, size as u64)?;
        let mut names = Names::default();
        let mut pos = 0usize;
        while pos + 8 <= block.len() {
            let ty = u16le(&block, pos);
            let len = u32le(&block, pos + 4) as usize;
            pos += 8;
            if pos + len > block.len() {
                return bad(&self.path, "NUP meta TLV runs past its block");
            }
            let text = || String::from_utf8_lossy(&block[pos..pos + len]).into_owned();
            match ty {
                META_TITLE_NAME => names.title = text(),
                META_PUBLISHER => names.publisher = text(),
                META_SOURCE_DUMP => names.source_dump = text(),
                META_DISPLAY_VERSION => names.display_version = text(),
                _ => {}
            }
            pos += len;
        }
        Ok(names)
    }

    fn read_range(&mut self, off: u64, len: u64) -> Result<Vec<u8>> {
        if off.checked_add(len).is_none_or(|end| end > self.file_size) {
            return bad(&self.path, "NUP read is outside the file");
        }
        let mut buf = vec![0u8; len as usize];
        self.file
            .seek(SeekFrom::Start(off))
            .and_then(|_| self.file.read_exact(&mut buf))
            .map_err(|e| horizon::Error(format!("{}: {e}", self.path.display())))?;
        Ok(buf)
    }

    /// The packages that give a title its program, as Eglantine's loader picks them: the base's
    /// ExeFS, overridden by the best update's when that has one; or, with no base ExeFS, a
    /// standalone update's ExeFS on its own. Returns (program package, ExeFS package). Add-on
    /// packages carry no program code and are not read.
    pub fn program(&self) -> Result<(usize, usize)> {
        let has_exefs = |i: usize| self.exefs_has_files(i);
        let base = self.packages.iter().position(|p| p.kind == Kind::Base);
        let update = self
            .packages
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == Kind::Update)
            .max_by_key(|(_, p)| p.version)
            .map(|(i, _)| i);
        match (base.filter(|&b| has_exefs(b)), update) {
            (Some(b), Some(u)) if has_exefs(u) => Ok((b, u)),
            (Some(b), _) => Ok((b, b)),
            (None, Some(u)) if has_exefs(u) => Ok((u, u)),
            _ => bad(&self.path, "NUP has no package with an ExeFS"),
        }
    }

    fn exefs_has_files(&self, package: usize) -> bool {
        self.packages.get(package).and_then(|p| p.exefs_dir).is_some_and(|d| self.dirs[d as usize].child_count > 0)
    }

    /// The files of a package's ExeFS, in directory order, each checked against its SHA-256.
    /// Subdirectories are not ExeFS members and are skipped. `None` when the package has no
    /// ExeFS, or its ExeFS holds no files.
    pub fn exefs(&mut self, package: usize) -> Result<Option<Files>> {
        let Some(dir) = self.packages.get(package).and_then(|p| p.exefs_dir) else {
            return Ok(None);
        };
        let dir = dir as usize;
        let (first, count) = (self.dirs[dir].first_child, self.dirs[dir].child_count);
        let mut out = Vec::new();
        for slot in first..first + count {
            let child = self.children[slot] as usize;
            if child < self.dirs.len() {
                continue;
            }
            let index = child - self.dirs.len();
            let name = self.members[index].name.clone();
            out.push((name, self.member(index)?));
        }
        Ok((!out.is_empty()).then_some(out))
    }

    fn member(&mut self, index: usize) -> Result<Vec<u8>> {
        let (name, size, sha256, off, ext_size, codec) = {
            let m = &self.members[index];
            (m.name.clone(), m.size, m.sha256, m.extent_offset, m.extent_size, m.codec)
        };
        let data = if size == 0 {
            Vec::new()
        } else if codec == CODEC_RAW {
            if ext_size != size {
                return bad(&self.path, format!("{name}: raw extent is {ext_size:#x} bytes for a {size:#x}-byte file"));
            }
            self.read_range(off, ext_size)?
        } else {
            let packed = self.read_range(off, ext_size)?;
            let mut out = vec![0u8; size as usize];
            let mut decoder = ruzstd::decoding::FrameDecoder::new();
            let written = decoder
                .decode_all(&packed, &mut out)
                .map_err(|e| horizon::Error(format!("{}: {name}: zstd: {e}", self.path.display())))?;
            if written as u64 != size {
                return bad(&self.path, format!("{name}: zstd extent decodes to {written:#x} bytes, not {size:#x}"));
            }
            out
        };
        if Sha256::digest(&data)[..] != sha256 {
            return bad(&self.path, format!("{name}: SHA-256 mismatch"));
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zstd frame of one raw block: what an encoder writes for input it cannot shrink.
    fn zstd_raw_frame(data: &[u8]) -> Vec<u8> {
        let mut f = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0]; // single segment, 4-byte content size
        f.extend((data.len() as u32).to_le_bytes());
        f.extend(&(((data.len() as u32) << 3) | 1).to_le_bytes()[..3]); // last block, raw
        f.extend(data);
        f
    }

    struct Member<'a> {
        name: &'a str,
        data: &'a [u8],
        zstd: bool,
    }

    struct Pkg<'a> {
        title_id: u64,
        version: u32,
        kind: u8,
        exefs: Option<Vec<Member<'a>>>,
        /// Adds a directory cycle: the ExeFS directory lists the package's root.
        cyclic: bool,
    }

    fn align16(n: usize) -> usize {
        n.next_multiple_of(0x10)
    }

    /// Lays out a NUP: superblock, TOC (records, children, pool), then the blob region.
    fn build(packages: &[Pkg]) -> Vec<u8> {
        // Names are interned once, in the order they are used.
        let mut pool = Vec::new();
        let mut intern = |s: &str| {
            let at = pool.len() as u32;
            pool.extend(s.as_bytes());
            (at, s.len() as u32)
        };
        let mut dir_names = Vec::new(); // root, exefs for each package
        let mut file_names = Vec::new();
        for p in packages {
            dir_names.push(intern(""));
            dir_names.push(intern("exefs"));
            for m in p.exefs.iter().flatten() {
                file_names.push(intern(m.name));
            }
        }
        let members: Vec<&Member> = packages.iter().flat_map(|p| p.exefs.iter().flatten()).collect();
        // Directories are numbered 2i (root) and 2i+1 (exefs); files follow them in the child index.
        let dc = packages.len() * 2;
        let mut dir_recs: Vec<((u32, u32), u32, u32)> = Vec::new(); // name, first child, child count
        let mut children: Vec<u32> = Vec::new();
        let mut member = 0usize;
        for (i, p) in packages.iter().enumerate() {
            let root_first = children.len() as u32;
            let mut root_children = 0u32;
            if p.exefs.is_some() {
                children.push(2 * i as u32 + 1);
                root_children += 1;
            }
            dir_recs.push((dir_names[2 * i], root_first, root_children));
            let exefs_first = children.len() as u32;
            let mut exefs_children = 0u32;
            for _ in p.exefs.iter().flatten() {
                children.push((dc + member) as u32);
                member += 1;
                exefs_children += 1;
            }
            if p.cyclic {
                children.push(2 * i as u32); // the root, below its own ExeFS
                exefs_children += 1;
            }
            dir_recs.push((dir_names[2 * i + 1], exefs_first, exefs_children));
        }
        // Stored bytes and their 16-byte aligned offsets within the blob region.
        let stored: Vec<Vec<u8>> =
            members.iter().map(|m| if m.zstd { zstd_raw_frame(m.data) } else { m.data.to_vec() }).collect();
        let mut offsets = Vec::new();
        let mut at = 0usize;
        for s in &stored {
            at = align16(at);
            offsets.push(at);
            at += s.len();
        }
        let blob_len = at;

        let toc = |blob_offset: usize| -> Vec<u8> {
            let mut pkgs = Vec::new();
            for (i, p) in packages.iter().enumerate() {
                let mut r = [0u8; PACKAGE_SIZE];
                r[..8].copy_from_slice(&p.title_id.to_le_bytes());
                r[8..12].copy_from_slice(&(2 * i as u32).to_le_bytes());
                let exefs = if p.exefs.is_some() { 2 * i as u32 + 1 } else { NO_DIR };
                r[0xC..0x10].copy_from_slice(&exefs.to_le_bytes());
                r[0x10..0x14].copy_from_slice(&NO_DIR.to_le_bytes());
                r[0x14..0x18].copy_from_slice(&p.version.to_le_bytes());
                r[0x18] = p.kind;
                pkgs.extend(r);
            }
            let mut dirs = Vec::new();
            for ((no, nl), first, count) in &dir_recs {
                dirs.extend(no.to_le_bytes());
                dirs.extend(nl.to_le_bytes());
                dirs.extend(first.to_le_bytes());
                dirs.extend(count.to_le_bytes());
                dirs.extend([0u8; 8]);
            }
            let mut files = Vec::new();
            for (k, m) in members.iter().enumerate() {
                let (no, nl) = file_names[k];
                let (ext_off, ext_size) = if m.data.is_empty() {
                    (0, 0)
                } else {
                    ((blob_offset + offsets[k]) as u64, stored[k].len() as u64)
                };
                let mut r = [0u8; FILE_SIZE];
                r[0..4].copy_from_slice(&no.to_le_bytes());
                r[4..8].copy_from_slice(&nl.to_le_bytes());
                r[8..16].copy_from_slice(&(m.data.len() as u64).to_le_bytes());
                r[0x10..0x18].copy_from_slice(&ext_off.to_le_bytes());
                r[0x18..0x20].copy_from_slice(&ext_size.to_le_bytes());
                r[0x20..0x40].copy_from_slice(&sha2::Sha256::digest(m.data));
                r[0x40] = if m.zstd { CODEC_ZSTD } else { CODEC_RAW };
                files.extend(r);
            }
            let child_bytes: Vec<u8> = children.iter().flat_map(|c| c.to_le_bytes()).collect();
            let needed = TOC_HEADER_SIZE + pkgs.len() + dirs.len() + files.len();
            let pool_offset = needed + child_bytes.len();
            let mut out = TOC_MAGIC.to_le_bytes().to_vec();
            out.extend((packages.len() as u32).to_le_bytes());
            out.extend((dir_recs.len() as u64).to_le_bytes());
            out.extend((members.len() as u64).to_le_bytes());
            out.extend((pool_offset as u64).to_le_bytes());
            out.extend((pool.len() as u64).to_le_bytes());
            out.extend([0u8; 8]);
            out.extend(pkgs);
            out.extend(dirs);
            out.extend(files);
            out.extend(child_bytes);
            out.extend(&pool);
            out
        };
        // The TOC's size does not depend on the blob offset, so one pass with a placeholder fixes it.
        let toc_len = toc(0).len();
        let blob_offset = align16(SUPERBLOCK_SIZE + toc_len);
        let toc_bytes = toc(blob_offset);
        let mut blob = vec![0u8; blob_len];
        for (s, &at) in stored.iter().zip(&offsets) {
            blob[at..at + s.len()].copy_from_slice(s);
        }
        let file_size = blob_offset + blob.len();
        let mut sb = vec![0u8; SUPERBLOCK_SIZE];
        sb[..4].copy_from_slice(&MAGIC);
        sb[4..6].copy_from_slice(&(SUPERBLOCK_SIZE as u16).to_le_bytes());
        sb[6..8].copy_from_slice(&1u16.to_le_bytes());
        sb[8..16].copy_from_slice(&(SUPERBLOCK_SIZE as u64).to_le_bytes());
        sb[0x10..0x18].copy_from_slice(&(toc_bytes.len() as u64).to_le_bytes());
        sb[0x18..0x38].copy_from_slice(&sha2::Sha256::digest(&toc_bytes));
        sb[0x38..0x40].copy_from_slice(&(blob_offset as u64).to_le_bytes());
        sb[0x40..0x48].copy_from_slice(&(file_size as u64).to_le_bytes());
        sb[0x48..0x4C].copy_from_slice(&(packages.len() as u32).to_le_bytes());
        let mut out = sb;
        out.extend(&toc_bytes);
        out.resize(blob_offset, 0);
        out.extend(blob);
        out
    }

    fn open_bytes(tag: &str, bytes: &[u8]) -> Result<Nup> {
        let path = std::env::temp_dir().join(format!("switch2-nup-test-{}-{tag}.nup", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let nup = Nup::open(&path);
        let _ = std::fs::remove_file(&path);
        nup
    }

    fn base_with_files(files: Vec<Member<'_>>) -> Pkg<'_> {
        Pkg { title_id: 0x0100_0000_0000_1000, version: 0, kind: 0, exefs: Some(files), cyclic: false }
    }

    #[test]
    fn reads_raw_and_zstd_members() {
        let npdm = b"META synthetic npdm bytes".to_vec();
        let main = vec![7u8; 5000];
        let bytes = build(&[base_with_files(vec![
            Member { name: "main.npdm", data: &npdm, zstd: false },
            Member { name: "main", data: &main, zstd: true },
        ])]);
        let mut nup = open_bytes("read", &bytes).unwrap();
        let (program, exefs) = nup.program().unwrap();
        assert_eq!((program, exefs), (0, 0));
        assert_eq!(nup.packages[0].title_id, 0x0100_0000_0000_1000);
        let files = nup.exefs(exefs).unwrap().unwrap();
        assert_eq!(files, vec![("main.npdm".to_string(), npdm), ("main".to_string(), main)]);
    }

    #[test]
    fn rejects_a_toc_that_fails_its_hash() {
        let mut bytes = build(&[base_with_files(vec![Member { name: "main", data: b"abc", zstd: false }])]);
        bytes[0x80 + TOC_HEADER_SIZE] ^= 1; // the package record's title ID
        let Err(e) = open_bytes("toc", &bytes) else { panic!("a bad TOC opened") };
        assert!(e.0.contains("SHA-256"), "{e}");
    }

    #[test]
    fn rejects_a_member_that_fails_its_hash() {
        let mut bytes = build(&[base_with_files(vec![Member { name: "main", data: b"abcdef", zstd: false }])]);
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        let mut nup = open_bytes("member", &bytes).unwrap();
        let e = nup.exefs(0).unwrap_err();
        assert!(e.0.contains("SHA-256 mismatch"), "{e}");
    }

    #[test]
    fn rejects_a_directory_cycle() {
        let mut pkg = base_with_files(vec![Member { name: "main", data: b"abc", zstd: false }]);
        pkg.cyclic = true;
        let Err(e) = open_bytes("cycle", &build(&[pkg])) else { panic!("a cyclic tree opened") };
        assert!(e.0.contains("cycle"), "{e}");
    }

    #[test]
    fn a_standalone_update_is_the_program() {
        let bytes = build(&[Pkg {
            title_id: 0x0100_0000_0000_1800,
            version: 0x30000,
            kind: 1,
            exefs: Some(vec![Member { name: "main", data: b"x", zstd: false }]),
            cyclic: false,
        }]);
        let nup = open_bytes("standalone", &bytes).unwrap();
        assert_eq!(nup.program().unwrap(), (0, 0));
        assert_eq!(nup.packages[0].kind, Kind::Update);
    }

    #[test]
    fn an_update_exefs_overrides_the_base() {
        let base = base_with_files(vec![Member { name: "main", data: b"base", zstd: false }]);
        let update = Pkg {
            title_id: 0x0100_0000_0000_1800,
            version: 2,
            kind: 1,
            exefs: Some(vec![Member { name: "main", data: b"update", zstd: false }]),
            cyclic: false,
        };
        let nup = open_bytes("override", &build(&[base, update])).unwrap();
        assert_eq!(nup.program().unwrap(), (0, 1));
    }

    #[test]
    fn a_base_without_exefs_gives_way_to_the_update() {
        let base = Pkg { title_id: 0x0100_0000_0000_1000, version: 0, kind: 0, exefs: None, cyclic: false };
        let update = Pkg {
            title_id: 0x0100_0000_0000_1800,
            version: 2,
            kind: 1,
            exefs: Some(vec![Member { name: "main", data: b"u", zstd: false }]),
            cyclic: false,
        };
        let nup = open_bytes("gives-way", &build(&[base, update])).unwrap();
        assert_eq!(nup.program().unwrap(), (1, 1));
    }

    #[test]
    fn a_container_without_an_exefs_is_refused() {
        let base = Pkg { title_id: 0x0100_0000_0000_1000, version: 0, kind: 0, exefs: None, cyclic: false };
        let nup = open_bytes("no-exefs", &build(&[base])).unwrap();
        assert!(nup.program().is_err());
    }
}
