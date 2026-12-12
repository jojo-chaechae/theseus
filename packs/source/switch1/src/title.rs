//! A title's code: the program NCA's ExeFS from an NSP (the update's, when one is given), and the
//! NSO modules laid out in the guest address space as Horizon's loader does.

use crate::keys::Keys;
use crate::nca::{ContentType, Nca, Slice, ticket_title_key};
use crate::nso::Nso;
use crate::{Result, err, u32le, u64le};
use std::path::Path;

/// Where the first module is loaded. Horizon picks an ASLR address in the 39-bit code region;
/// this is the region's start, which is also free on the hosts so far (guest address = host
/// address).
pub const CODE_BASE: u64 = 0x800_0000;

/// The order the loader places ExeFS modules in.
const MODULE_ORDER: [&str; 13] = [
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6", "subsdk7", "subsdk8",
    "subsdk9", "sdk",
];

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
    let mut modules = Vec::new();
    let mut at = CODE_BASE;
    for name in MODULE_ORDER {
        if let Some((_, b)) = files.iter().find(|(n, _)| n == name) {
            let nso = Nso::parse(name, b)?;
            let size = nso.size();
            modules.push((at, nso));
            at += size;
        }
    }
    if modules.is_empty() {
        return err("ExeFS has no modules");
    }
    Ok(Title { program_id, npdm, modules })
}

/// The parts of `main.npdm`'s META header the runtime needs.
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    pub is_64bit: bool,
    /// 0: 32-bit, 1: 36-bit, 2: 32-bit without the reserved region, 3: 39-bit.
    pub address_space: u8,
    pub main_thread_priority: u8,
    pub main_thread_core: u8,
    pub main_thread_stack_size: u32,
    pub system_resource_size: u32,
}

impl Meta {
    pub fn parse(npdm: &[u8]) -> Result<Meta> {
        if npdm.len() < 0x80 || &npdm[..4] != b"META" {
            return err("main.npdm: no META header");
        }
        let flags = npdm[0xc];
        Ok(Meta {
            is_64bit: flags & 1 != 0,
            address_space: (flags >> 1) & 7,
            main_thread_priority: npdm[0xe],
            main_thread_core: npdm[0xf],
            main_thread_stack_size: u32le(npdm, 0x1c),
            system_resource_size: u32le(npdm, 0x14),
        })
    }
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
        self.modules.iter().find_map(|(base, m)| {
            let mem = flat(m);
            Dynamic::parse(&mem).symbols(*base, &mem).into_iter().find(|s| s.name == name).map(|s| s.addr)
        })
    }

    /// The address of a data object a module exports, the first module in load order winning.
    pub fn export_object(&self, name: &str) -> Option<u64> {
        self.modules.iter().find_map(|(base, m)| {
            let mem = flat(m);
            let d = Dynamic::parse(&mem);
            (0..d.nsyms)
                .filter_map(|i| d.sym(&mem, i))
                .find(|(n, info, shndx, value, _)| info & 0xf == 1 && *shndx != 0 && *value != 0 && n == name)
                .map(|(_, _, _, value, _)| base + value)
        })
    }

    /// The loaded image: every module's segments with their dynamic relocations applied (as rtld
    /// does at run time), the first module's start as the entry, the dynamic symbols each module
    /// defines, and every relocated pointer into code as an unnamed function symbol (vtables and
    /// function pointer tables are how most game code is reached).
    pub fn image(&self) -> image::Image {
        self.image_with(true)
    }

    /// The image to run: the same, with the segments as the loader leaves them (unrelocated);
    /// the title's own rtld relocates them at run time, as on the console.
    pub fn runtime_image(&self) -> image::Image {
        self.image_with(false)
    }

    fn image_with(&self, relocated: bool) -> image::Image {
        use image::{PF_R, PF_W, PF_X};
        let mut mems: Vec<Vec<u8>> = self.modules.iter().map(|(_, m)| flat(m)).collect();
        let dyns: Vec<Dynamic> = self.modules.iter().zip(&mems).map(|(_, mem)| Dynamic::parse(mem)).collect();
        let mut symbols = Vec::new();
        for (((base, m), mem), d) in self.modules.iter().zip(&mems).zip(&dyns) {
            symbols.extend(d.symbols(*base, mem));
            symbols.push(image::Symbol { name: format!("{}_start", m.name), addr: *base, size: 0, is_func: true });
        }
        // Exported definitions by name, the first module in load order winning.
        let mut exports = std::collections::HashMap::new();
        for s in symbols.iter().filter(|s| !s.name.is_empty()) {
            exports.entry(s.name.clone()).or_insert(s.addr);
        }
        let in_code = |a: u64| self.modules.iter().any(|(b, m)| a >= b + m.segments[0].0 && a < b + m.segments[1].0);
        let mut pointers = std::collections::BTreeSet::new();
        for (((base, _), mem), d) in self.modules.iter().zip(mems.iter_mut()).zip(&dyns) {
            for v in d.relocate(*base, mem, &exports) {
                if in_code(v) {
                    pointers.insert(v);
                }
            }
        }
        let named: std::collections::HashSet<u64> = symbols.iter().map(|s| s.addr).collect();
        for p in pointers.into_iter().filter(|p| !named.contains(p)) {
            symbols.push(image::Symbol { name: String::new(), addr: p, size: 0, is_func: true });
        }
        if !relocated {
            mems = self.modules.iter().map(|(_, m)| flat(m)).collect();
        }
        let mut segments = Vec::new();
        for ((base, m), mem) in self.modules.iter().zip(&mems) {
            let ends = [m.segments[1].0, m.segments[2].0, m.size()];
            for (i, (off, data)) in m.segments.iter().enumerate() {
                let flags = [PF_R | PF_X, PF_R, PF_R | PF_W][i];
                let data = mem[*off as usize..*off as usize + data.len()].to_vec();
                segments.push(image::Segment { vaddr: base + off, memsz: ends[i] - off, data, flags });
            }
        }
        symbols.sort_by_key(|s| s.addr);
        image::Image { machine: image::EM_AARCH64, entry: self.modules[0].0, segments, symbols }
    }
}

/// The module's memory from its base: text, rodata and data at their offsets, bss zero.
fn flat(m: &Nso) -> Vec<u8> {
    let mut v = vec![0u8; m.size() as usize];
    for (off, d) in &m.segments {
        v[*off as usize..*off as usize + d.len()].copy_from_slice(d);
    }
    v
}

const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_JUMP_SLOT: u32 = 1026;
const R_AARCH64_RELATIVE: u32 = 1027;

/// The parts of a module's dynamic section the loader uses, as offsets from the module base.
#[derive(Default)]
struct Dynamic {
    symtab: Option<usize>,
    strtab: Option<usize>,
    strsz: usize,
    nsyms: usize,
    rela: (usize, usize),
    jmprel: (usize, usize),
    relr: (usize, usize),
}

fn get32(mem: &[u8], o: usize) -> Option<u32> {
    mem.get(o..o + 4).map(|_| u32le(mem, o))
}

fn get64(mem: &[u8], o: usize) -> Option<u64> {
    mem.get(o..o + 8).map(|_| u64le(mem, o))
}

impl Dynamic {
    /// Found through the MOD0 header, whose offset is the module's second word.
    fn parse(mem: &[u8]) -> Dynamic {
        let mut d = Dynamic::default();
        let Some(mod0) = get32(mem, 4).map(|x| x as usize) else { return d };
        if mem.get(mod0..mod0 + 4) != Some(b"MOD0") {
            return d;
        }
        let Some(rel) = get32(mem, mod0 + 4) else { return d };
        let mut at = (mod0 as i64 + rel as i32 as i64) as usize;
        let mut hash = None;
        while let (Some(tag), Some(val)) = (get64(mem, at), get64(mem, at + 8)) {
            let v = val as usize;
            match tag {
                0 => break,
                2 => d.jmprel.1 = v,
                4 => hash = Some(v),
                5 => d.strtab = Some(v),
                6 => d.symtab = Some(v),
                7 => d.rela.0 = v,
                8 => d.rela.1 = v,
                10 => d.strsz = v,
                23 => d.jmprel.0 = v,
                35 => d.relr.1 = v,
                36 => d.relr.0 = v,
                _ => {}
            }
            at += 16;
        }
        d.nsyms = match (hash.and_then(|h| get32(mem, h + 4)), d.symtab, d.strtab) {
            (Some(n), _, _) => n as usize,
            (None, Some(s), Some(t)) if t > s => (t - s) / 24,
            _ => 0,
        };
        d
    }

    fn sym(&self, mem: &[u8], i: usize) -> Option<(String, u8, u16, u64, u64)> {
        let e = self.symtab? + i * 24;
        let s = mem.get(e..e + 24)?;
        let strtab = self.strtab?;
        let no = u32le(s, 0) as usize;
        let name = mem
            .get(strtab + no..strtab + self.strsz.max(no + 1))
            .and_then(|b| b.split(|&c| c == 0).next())
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        Some((name, s[4], crate::u16le(s, 6), u64le(s, 8), u64le(s, 16)))
    }

    /// Defined function symbols.
    fn symbols(&self, base: u64, mem: &[u8]) -> Vec<image::Symbol> {
        (0..self.nsyms)
            .filter_map(|i| self.sym(mem, i))
            .filter(|(_, info, shndx, value, _)| info & 0xf == 2 && *shndx != 0 && *value != 0)
            .map(|(name, _, _, value, size)| image::Symbol { name, addr: base + value, size, is_func: true })
            .collect()
    }

    /// Apply the relocations; returns the pointer values written.
    fn relocate(&self, base: u64, mem: &mut [u8], exports: &std::collections::HashMap<String, u64>) -> Vec<u64> {
        let mut written = Vec::new();
        let mut put = |mem: &mut [u8], off: u64, v: u64| {
            if let Some(b) = mem.get_mut(off as usize..off as usize + 8) {
                b.copy_from_slice(&v.to_le_bytes());
                written.push(v);
            }
        };
        for (start, size) in [self.rela, self.jmprel] {
            for e in (start..start + size).step_by(24) {
                let (Some(off), Some(info), Some(addend)) = (get64(mem, e), get64(mem, e + 8), get64(mem, e + 16))
                else {
                    break;
                };
                let (ty, symi) = (info as u32, (info >> 32) as usize);
                let value = match ty {
                    R_AARCH64_RELATIVE => Some(base.wrapping_add(addend)),
                    R_AARCH64_ABS64 | R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT => {
                        self.sym(mem, symi).and_then(|(name, _, shndx, value, _)| {
                            let s =
                                if shndx != 0 && value != 0 { Some(base + value) } else { exports.get(&name).copied() };
                            s.map(|s| s.wrapping_add(if ty == R_AARCH64_ABS64 { addend } else { 0 }))
                        })
                    }
                    _ => None,
                };
                if let Some(v) = value {
                    put(mem, off, v);
                }
            }
        }
        // RELR: an address, then bitmaps of the 63 words after it, each word relative.
        let mut next = 0u64;
        for e in (self.relr.0..self.relr.0 + self.relr.1).step_by(8) {
            let Some(w) = get64(mem, e) else { break };
            if w & 1 == 0 {
                let v = get64(mem, w as usize).unwrap_or(0);
                put(mem, w, base.wrapping_add(v));
                next = w + 8;
            } else {
                for bit in 1..64 {
                    if w >> bit & 1 != 0 {
                        let at = next + (bit - 1) * 8;
                        let v = get64(mem, at as usize).unwrap_or(0);
                        put(mem, at, base.wrapping_add(v));
                    }
                }
                next += 63 * 8;
            }
        }
        written
    }
}
