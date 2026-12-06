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
