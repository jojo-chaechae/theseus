//! Executable images: the loaded form of a guest program's code and data, independent of the
//! container it came from. ELF64 for now; NSO/NRO and others come with their source platform packs.

use std::fmt;
use std::path::Path;

pub const EM_AARCH64: u16 = 183;
pub const EM_X86_64: u16 = 62;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

#[derive(Clone, Debug)]
pub struct Segment {
    pub vaddr: u64,
    pub memsz: u64,
    /// The file bytes (`filesz` of them); the rest up to `memsz` is zero.
    pub data: Vec<u8>,
    pub flags: u32,
}

impl Segment {
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.vaddr && addr < self.vaddr + self.memsz
    }
}

#[derive(Clone, Debug)]
pub struct Symbol {
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub is_func: bool,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub machine: u16,
    pub entry: u64,
    pub segments: Vec<Segment>,
    pub symbols: Vec<Symbol>,
}

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn err<T>(msg: impl Into<String>) -> Result<T, Error> {
    Err(Error(msg.into()))
}

struct Rd<'a>(&'a [u8]);

impl Rd<'_> {
    fn u8(&self, o: usize) -> Result<u8, Error> {
        self.0.get(o).copied().ok_or_else(|| Error(format!("truncated ELF at {o:#x}")))
    }
    fn u16(&self, o: usize) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.bytes(o, 2)?.try_into().unwrap()))
    }
    fn u32(&self, o: usize) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.bytes(o, 4)?.try_into().unwrap()))
    }
    fn u64(&self, o: usize) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.bytes(o, 8)?.try_into().unwrap()))
    }
    fn bytes(&self, o: usize, n: usize) -> Result<&[u8], Error> {
        o.checked_add(n)
            .and_then(|e| self.0.get(o..e))
            .ok_or_else(|| Error(format!("truncated ELF: {n} bytes at {o:#x}")))
    }
    fn cstr(&self, o: usize) -> Result<String, Error> {
        let rest = self.0.get(o..).ok_or_else(|| Error(format!("string offset {o:#x} out of range")))?;
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
    }
}

impl Image {
    pub fn load(path: &Path) -> Result<Image, Error> {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Image::parse_elf(&bytes)
    }

    /// Parse a little-endian ELF64 executable: its PT_LOAD segments and, when present, its
    /// symbol table.
    pub fn parse_elf(b: &[u8]) -> Result<Image, Error> {
        let r = Rd(b);
        if r.bytes(0, 4)? != b"\x7fELF" {
            return err("not an ELF file");
        }
        if r.u8(4)? != 2 || r.u8(5)? != 1 {
            return err("only little-endian ELF64 is supported");
        }
        let machine = r.u16(0x12)?;
        let entry = r.u64(0x18)?;
        let phoff = r.u64(0x20)? as usize;
        let shoff = r.u64(0x28)? as usize;
        let phentsize = r.u16(0x36)? as usize;
        let phnum = r.u16(0x38)? as usize;
        let shentsize = r.u16(0x3a)? as usize;
        let shnum = r.u16(0x3c)? as usize;

        let mut segments = Vec::new();
        for i in 0..phnum {
            let p = phoff + i * phentsize;
            if r.u32(p)? != 1 {
                continue; // PT_LOAD only
            }
            let flags = r.u32(p + 4)?;
            let off = r.u64(p + 8)? as usize;
            let vaddr = r.u64(p + 16)?;
            let filesz = r.u64(p + 32)? as usize;
            let memsz = r.u64(p + 40)?;
            if (filesz as u64) > memsz {
                return err(format!("segment at {vaddr:#x}: filesz > memsz"));
            }
            segments.push(Segment { vaddr, memsz, data: r.bytes(off, filesz)?.to_vec(), flags });
        }
        if segments.is_empty() {
            return err("no loadable segments");
        }

        let mut symbols = Vec::new();
        for i in 0..shnum {
            let s = shoff + i * shentsize;
            if r.u32(s + 4)? != 2 {
                continue; // SHT_SYMTAB
            }
            let off = r.u64(s + 24)? as usize;
            let size = r.u64(s + 32)? as usize;
            let link = r.u32(s + 40)? as usize;
            let entsize = r.u64(s + 56)? as usize;
            let strtab = shoff + link * shentsize;
            let stroff = r.u64(strtab + 24)? as usize;
            if entsize == 0 {
                continue;
            }
            for j in 0..size / entsize {
                let e = off + j * entsize;
                let name_off = r.u32(e)? as usize;
                let info = r.u8(e + 4)?;
                let shndx = r.u16(e + 6)?;
                let value = r.u64(e + 8)?;
                let sz = r.u64(e + 16)?;
                if shndx == 0 || value == 0 {
                    continue;
                }
                let ty = info & 0xf;
                symbols.push(Symbol { name: r.cstr(stroff + name_off)?, addr: value, size: sz, is_func: ty == 2 });
            }
        }
        symbols.sort_by_key(|s| s.addr);
        Ok(Image { machine, entry, segments, symbols })
    }

    /// A minimal ELF64 executable holding this image: one PT_LOAD per segment and the symbols in
    /// a symbol table, for loaders that take ELF (the core runtime, the interpreter fallback).
    pub fn write_elf(&self) -> Vec<u8> {
        let ph = 64;
        let mut data_off = ph + 56 * self.segments.len();
        let mut o = vec![0u8; data_off];
        let mut phdrs = Vec::new();
        for s in &self.segments {
            data_off = data_off.next_multiple_of(16);
            o.resize(data_off, 0);
            o.extend_from_slice(&s.data);
            phdrs.push((data_off as u64, s));
            data_off = o.len();
        }
        // Symbol table: a null symbol, then one per symbol (section index ABS).
        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24];
        for sym in &self.symbols {
            let name = strtab.len() as u32;
            strtab.extend_from_slice(sym.name.as_bytes());
            strtab.push(0);
            symtab.extend(name.to_le_bytes());
            symtab.push(if sym.is_func { 0x12 } else { 0x11 }); // GLOBAL, FUNC / OBJECT
            symtab.push(0);
            symtab.extend(0xfff1u16.to_le_bytes());
            symtab.extend(sym.addr.to_le_bytes());
            symtab.extend(sym.size.to_le_bytes());
        }
        let sym_off = o.len().next_multiple_of(8);
        o.resize(sym_off, 0);
        o.extend_from_slice(&symtab);
        let str_off = o.len();
        o.extend_from_slice(&strtab);
        let sh_off = o.len().next_multiple_of(8);
        o.resize(sh_off, 0);
        let sh = |ty: u32, off: usize, size: usize, link: u32, entsize: u64| {
            let mut h = vec![0u8; 64];
            h[4..8].copy_from_slice(&ty.to_le_bytes());
            h[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            h[32..40].copy_from_slice(&(size as u64).to_le_bytes());
            h[40..44].copy_from_slice(&link.to_le_bytes());
            h[56..64].copy_from_slice(&entsize.to_le_bytes());
            h
        };
        let shdrs = [sh(0, 0, 0, 0, 0), sh(2, sym_off, symtab.len(), 2, 24), sh(3, str_off, strtab.len(), 0, 0)];
        for h in shdrs {
            o.extend(h);
        }
        // ELF header.
        o[0..4].copy_from_slice(b"\x7fELF");
        o[4] = 2; // ELFCLASS64
        o[5] = 1; // little-endian
        o[6] = 1; // version
        o[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        o[0x12..0x14].copy_from_slice(&self.machine.to_le_bytes());
        o[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        o[0x18..0x20].copy_from_slice(&self.entry.to_le_bytes());
        o[0x20..0x28].copy_from_slice(&(ph as u64).to_le_bytes());
        o[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
        o[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        o[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        o[0x38..0x3a].copy_from_slice(&(self.segments.len() as u16).to_le_bytes());
        o[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        o[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        for (i, (off, s)) in phdrs.iter().enumerate() {
            let p = ph + i * 56;
            o[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
            o[p + 4..p + 8].copy_from_slice(&s.flags.to_le_bytes());
            o[p + 8..p + 16].copy_from_slice(&off.to_le_bytes());
            o[p + 16..p + 24].copy_from_slice(&s.vaddr.to_le_bytes());
            o[p + 24..p + 32].copy_from_slice(&s.vaddr.to_le_bytes());
            o[p + 32..p + 40].copy_from_slice(&(s.data.len() as u64).to_le_bytes());
            o[p + 40..p + 48].copy_from_slice(&s.memsz.to_le_bytes());
            o[p + 48..p + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        }
        o
    }

    pub fn segment(&self, addr: u64) -> Option<&Segment> {
        self.segments.iter().find(|s| s.contains(addr))
    }

    pub fn is_exec(&self, addr: u64) -> bool {
        self.segment(addr).is_some_and(|s| s.flags & PF_X != 0)
    }

    /// Read bytes at a guest address (zero past the file bytes of a segment).
    pub fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let Some(s) = self.segment(addr) else { return false };
        let n = out.len() as u64;
        if addr + n > s.vaddr + s.memsz {
            return false;
        }
        for (i, o) in out.iter_mut().enumerate() {
            let off = (addr - s.vaddr) as usize + i;
            *o = s.data.get(off).copied().unwrap_or(0);
        }
        true
    }

    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b).then(|| u32::from_le_bytes(b))
    }

    pub fn symbol_at(&self, addr: u64) -> Option<&Symbol> {
        self.symbols.iter().find(|s| s.addr == addr && s.is_func)
    }

    /// Function symbols that point into executable segments.
    pub fn function_symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.symbols.iter().filter(|s| s.is_func && self.is_exec(s.addr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elf_round_trip() {
        let img = Image {
            machine: EM_AARCH64,
            entry: 0x1000,
            segments: vec![
                Segment { vaddr: 0x1000, memsz: 0x1000, data: vec![1, 2, 3, 4], flags: PF_R | PF_X },
                Segment { vaddr: 0x3000, memsz: 0x2000, data: vec![9; 10], flags: PF_R | PF_W },
            ],
            symbols: vec![
                Symbol { name: "start".into(), addr: 0x1000, size: 4, is_func: true },
                Symbol { name: String::new(), addr: 0x1004, size: 0, is_func: true },
            ],
        };
        let back = Image::parse_elf(&img.write_elf()).unwrap();
        assert_eq!(back.entry, 0x1000);
        assert_eq!(back.segments.len(), 2);
        assert_eq!(back.segments[1].data, vec![9; 10]);
        assert_eq!(back.segments[1].memsz, 0x2000);
        assert_eq!(back.read_u32(0x1000), Some(0x04030201));
        assert_eq!(back.function_symbols().count(), 2);
        assert_eq!(back.symbols[0].name, "start");
    }
}
