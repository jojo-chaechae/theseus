//! Offline extraction of Maxwell shader programs from guest images and asset containers.
//!
//! Scans raw executable segments and RomFS payloads (including `Yaz0`, `zstd`, and `SARC`
//! wrappers) for `BNSH`, `BAHS` (`sharcb`), and `GLSLC` shader containers, normalizes the stage
//! binaries to match the runtime's [`shader::translate`] input layout, and translates them to
//! Core [`shaders::TranslatedProgram`] entries.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

use shaders::{Stage as CoreStage, TranslatedProgram, spv_hash};

use crate::shader::{self, Options, Stage};

const CTL_MAGIC: [u8; 4] = [0x34, 0x12, 0x76, 0x98];
const GFX_MAGIC: [u8; 4] = [0x78, 0x56, 0x34, 0x12];
const CS_MAGIC: [u8; 4] = [0x79, 0x56, 0x34, 0x12];
const GLSLC_MAGIC: [u8; 4] = [0x91, 0x68, 0x86, 0x19];
const BNSH_MAGIC: [u8; 8] = *b"BNSH\0\0\0\0";
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const MAX_DECOMPRESS_BYTES: usize = 512 << 20;
const MAX_SCAN_DEPTH: u8 = 8;

const SELF_BRANCH: [u64; 2] = [0xe240_0fff_ff87_000f, 0xe240_0fff_ff07_000f];

fn u16le(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}

fn u32le(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn u32be(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn i32le(b: &[u8], o: usize) -> Option<i32> {
    Some(i32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn u64le(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

/// FNV-1a 64-bit hash over byte slices.
fn fnv_bytes(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for &b in *part {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// A raw Maxwell stage program extracted from a container before translation.
#[derive(Clone, Debug)]
pub struct Extracted {
    pub guest_key: u64,
    pub stage: Stage,
    pub code: Vec<u8>,
    pub local_size: [u32; 3],
    pub shared_size: u32,
    pub source: String,
}

/// Summary of an extraction and AOT translation run.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub blobs_scanned: usize,
    pub raw_found: usize,
    pub raw_unique: usize,
    pub translated: usize,
    pub skipped_stage: usize,
    pub failed: usize,
    pub zstd_skipped: usize,
}

/// Collects deduplicated raw Maxwell shaders across files and memory segments.
#[derive(Default)]
pub struct Collector {
    unique: HashMap<(u64, u8), usize>,
    items: Vec<Extracted>,
    pub report: Report,
    zstd_available: Option<bool>,
}

impl Collector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn extracted(&self) -> &[Extracted] {
        &self.items
    }

    /// Scans a binary blob (an executable segment, container file, or RomFS entry).
    pub fn scan_blob(&mut self, label: &str, data: &[u8]) {
        self.report.blobs_scanned += 1;
        self.scan_inner(label, data, 0);
    }

    fn scan_inner(&mut self, label: &str, data: &[u8], depth: u8) {
        if depth >= MAX_SCAN_DEPTH || data.len() < 8 {
            return;
        }
        if data.starts_with(b"Yaz0") {
            if let Some(decoded) = decode_yaz0(data) {
                self.scan_inner(label, &decoded, depth + 1);
            }
            return;
        }
        if data.starts_with(&ZSTD_MAGIC) {
            if let Some(decoded) = self.decode_zstd(data) {
                self.scan_inner(label, &decoded, depth + 1);
            }
            return;
        }
        if data.starts_with(b"SARC") {
            for (name, slice) in parse_sarc(data) {
                self.scan_inner(&format!("{label}/{name}"), slice, depth + 1);
            }
            return;
        }
        if data.starts_with(b"BAHS") {
            self.scan_bahs(label, data);
        }
        self.scan_bnsh(label, data);
        self.scan_glslc(label, data);
    }

    fn decode_zstd(&mut self, data: &[u8]) -> Option<Vec<u8>> {
        let ok = *self.zstd_available.get_or_insert_with(|| {
            Command::new("zstd").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok()
        });
        if !ok {
            self.report.zstd_skipped += 1;
            return None;
        }
        let mut child = Command::new("zstd")
            .args(["-dc", "-q"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut stdin = child.stdin.take()?;
        let mut stdout = child.stdout.take()?;
        let out = std::thread::scope(|s| {
            let writer = s.spawn(move || {
                let _ = stdin.write_all(data);
            });
            let mut buf = Vec::new();
            let read_res = stdout.by_ref().take(MAX_DECOMPRESS_BYTES as u64 + 1).read_to_end(&mut buf);
            let _ = writer.join();
            let status = child.wait().ok()?;
            (status.success() && read_res.is_ok() && buf.len() <= MAX_DECOMPRESS_BYTES).then_some(buf)
        })?;
        Some(out)
    }

    fn push_raw(&mut self, source: String, stage_raw: Option<Stage>, ctl: &[u8], code_area: &[u8]) {
        let Some(stage) = stage_raw else {
            self.report.skipped_stage += 1;
            return;
        };
        let Some((code, local_size, shared_size)) = normalize_program(stage, ctl, code_area) else {
            return;
        };
        let ctl_key = &ctl[..ctl.len().min(0x880)];
        let guest_key = fnv_bytes(&[ctl_key, &code]);
        let st_id = match stage {
            Stage::Vertex => 0,
            Stage::Fragment => 1,
            Stage::Compute => 2,
        };
        self.report.raw_found += 1;
        if let std::collections::hash_map::Entry::Vacant(e) = self.unique.entry((guest_key, st_id)) {
            e.insert(self.items.len());
            self.items.push(Extracted { guest_key, stage, code, local_size, shared_size, source });
            self.report.raw_unique = self.items.len();
        }
    }

    fn scan_bnsh(&mut self, label: &str, d: &[u8]) {
        for base in find_all(d, &BNSH_MAGIC) {
            if d.get(base + 0x60..base + 0x64) != Some(b"grsc") {
                continue;
            }
            let (Some(nvar), Some(pvar)) = (u32le(d, base + 0x7c), u64le(d, base + 0x80)) else {
                continue;
            };
            let pvar = pvar as usize;
            for v in 0..nvar as usize {
                let Some(prog_rel) = u64le(d, base.saturating_add(pvar).saturating_add(v * 0x40 + 0x10)) else {
                    break;
                };
                if prog_rel == 0 {
                    continue;
                }
                let prog = base.saturating_add(prog_rel as usize);
                // 6 NVN stages: vertex(0), hull(1), domain(2), geometry(3), pixel(4), compute(5).
                for si in 0..6usize {
                    let Some(sc_rel) = u64le(d, prog.saturating_add(8 + si * 8)) else {
                        break;
                    };
                    if sc_rel == 0 {
                        continue;
                    }
                    let sc = base.saturating_add(sc_rel as usize);
                    let (Some(pctl), Some(pcode), Some(ncode), Some(nctl)) =
                        (u64le(d, sc + 8), u64le(d, sc + 16), u32le(d, sc + 24), u32le(d, sc + 28))
                    else {
                        continue;
                    };
                    let (Some(ctl), Some(code)) = (
                        d.get(base + pctl as usize..base + pctl as usize + nctl as usize),
                        d.get(base + pcode as usize..base + pcode as usize + ncode as usize),
                    ) else {
                        continue;
                    };
                    let st = match si {
                        0 => Some(Stage::Vertex),
                        4 => Some(Stage::Fragment),
                        5 => Some(Stage::Compute),
                        _ => None,
                    };
                    if !valid_nvn1_pair(st, ctl, code) {
                        continue;
                    }
                    self.push_raw(format!("{label}#BNSH@{base:#x}#v{v}"), st, ctl, code);
                }
            }
        }
    }

    fn scan_bahs(&mut self, label: &str, d: &[u8]) {
        let (Some(rsz), Some(region)) = (u32le(d, 0x18), u32le(d, 0x1c)) else {
            return;
        };
        let (rsz, region) = (rsz as usize, region as usize);
        if region.saturating_add(rsz) > d.len() || region < 0x20 {
            return;
        }
        let mut last_ctl_end = 0usize;
        for a in (0..=region - 16).step_by(4) {
            if a < last_ctl_end {
                continue;
            }
            let (Some(off), Some(z), Some(csz), Some(rel)) =
                (u32le(d, a), u32le(d, a + 4), u32le(d, a + 8), i32le(d, a + 12))
            else {
                break;
            };
            let (off, csz) = (off as usize, csz as usize);
            if z != 0 || !off.is_multiple_of(0x100) || !(0x760..=0x10000).contains(&csz) {
                continue;
            }
            let Some(c) = a.checked_add_signed(rel as isize) else { continue };
            let Some(ctl) = d.get(c..c + csz) else { continue };
            if c + csz > region || !ctl.starts_with(&CTL_MAGIC) {
                continue;
            }
            let Some(ncode) = u32le(ctl, 0x704) else { continue };
            let ncode = ncode as usize;
            let Some(code) = d.get(region + off..region + off + ncode) else { continue };
            if off + ncode > rsz {
                continue;
            }
            let st = stage_from_code(code);
            if !valid_nvn1_pair(st, ctl, code) {
                continue;
            }
            last_ctl_end = c + csz;
            self.push_raw(format!("{label}#BAHS@{a:#x}"), st, ctl, code);
        }
    }

    fn scan_glslc(&mut self, label: &str, d: &[u8]) {
        for h in find_all(d, &GLSLC_MAGIC) {
            let Some(size) = u32le(d, h + 0x44) else { continue };
            let size = size as usize;
            if size <= 0x760 || h.saturating_add(size) > d.len() {
                continue;
            }
            let slice = &d[h..h + size];
            if let Some(secs) = parse_glslc_sections(slice)
                && !secs.is_empty()
            {
                for (ctl, code) in secs {
                    let st = glslc_stage(ctl, code);
                    if valid_nvn1_pair(st, ctl, code) {
                        self.push_raw(format!("{label}#GLSLC@{h:#x}"), st, ctl, code);
                    }
                }
                continue;
            }
            let Some(c_rel) = find_first(slice, &CTL_MAGIC) else { continue };
            let (Some(nctl), Some(ncode)) = (u32le(slice, c_rel + 0x20), u32le(slice, c_rel + 0x704)) else {
                continue;
            };
            let (nctl, ncode) = (nctl as usize, ncode as usize);
            if nctl < 0x760 || !nctl.is_multiple_of(4) {
                continue;
            }
            let (Some(ctl), Some(code)) =
                (slice.get(c_rel..c_rel + nctl), slice.get(c_rel + nctl..c_rel + nctl + ncode))
            else {
                continue;
            };
            let st = glslc_stage(ctl, code);
            if valid_nvn1_pair(st, ctl, code) {
                self.push_raw(format!("{label}#GLSLC@{h:#x}"), st, ctl, code);
            }
        }
    }

    /// Translates all collected unique shaders into SPIR-V programs ready for [`shaders::Store`].
    pub fn translate_all(&mut self) -> Vec<TranslatedProgram> {
        let mut out = Vec::new();
        let mut seen_spv = BTreeMap::<(u64, CoreStage), usize>::new();
        for item in &self.items {
            match item.stage {
                Stage::Vertex => {
                    // Emit both NVN depth modes (default -1..1 and 0..1); identical SPIR-Vs
                    // collapse cleanly by `spv_hash`.
                    for (variant, depth_gl) in [(0u32, true), (1u32, false)] {
                        let opts =
                            Options { descriptor_set: 0, depth_minus_one_to_one: depth_gl, ..Default::default() };
                        Self::try_translate(&mut self.report, item, variant, &opts, &mut out, &mut seen_spv);
                    }
                }
                Stage::Fragment => {
                    let opts = Options { descriptor_set: 1, ..Default::default() };
                    Self::try_translate(&mut self.report, item, 0, &opts, &mut out, &mut seen_spv);
                }
                Stage::Compute => {
                    let opts = Options {
                        descriptor_set: 0,
                        local_size: item.local_size,
                        shared_size: item.shared_size,
                        ..Default::default()
                    };
                    Self::try_translate(&mut self.report, item, 0, &opts, &mut out, &mut seen_spv);
                }
            }
        }
        out
    }

    fn try_translate(
        report: &mut Report,
        item: &Extracted,
        variant: u32,
        opts: &Options,
        out: &mut Vec<TranslatedProgram>,
        seen_spv: &mut BTreeMap<(u64, CoreStage), usize>,
    ) {
        match shader::translate(item.stage, &item.code, opts) {
            Ok(sh) => {
                let h = spv_hash(&sh.spirv);
                let stage = to_core_stage(item.stage);
                if let std::collections::btree_map::Entry::Vacant(e) = seen_spv.entry((h, stage)) {
                    e.insert(out.len());
                    report.translated += 1;
                }
                out.push(TranslatedProgram {
                    guest_key: item.guest_key,
                    variant,
                    stage,
                    spv_hash: h,
                    spirv: sh.spirv,
                    source: item.source.clone(),
                });
            }
            Err(_) => {
                report.failed += 1;
            }
        }
    }
}

fn to_core_stage(s: Stage) -> CoreStage {
    match s {
        Stage::Vertex => CoreStage::Vertex,
        Stage::Fragment => CoreStage::Fragment,
        Stage::Compute => CoreStage::Compute,
    }
}

fn valid_nvn1_pair(st: Option<Stage>, ctl: &[u8], code: &[u8]) -> bool {
    let Some(st) = st else { return false };
    if ctl.len() < 0x708 || !ctl.starts_with(&CTL_MAGIC) {
        return false;
    }
    if u32le(ctl, 0x704).is_none_or(|n| n as usize != code.len()) {
        return false;
    }
    match st {
        Stage::Compute => !code.starts_with(&GFX_MAGIC),
        Stage::Vertex | Stage::Fragment => code.starts_with(&GFX_MAGIC) && code.len() >= 0x88,
    }
}

fn stage_from_code(code: &[u8]) -> Option<Stage> {
    if code.starts_with(&CS_MAGIC) {
        return Some(Stage::Compute);
    }
    if code.starts_with(&GFX_MAGIC) && code.len() >= 0x34 {
        let w = u32le(code, 0x30)?;
        return match (w >> 10) & 0xf {
            0 if (w & 0x1f) == 1 => Some(Stage::Vertex),
            1 => Some(Stage::Vertex),
            5 => Some(Stage::Fragment),
            _ => None,
        };
    }
    None
}

fn glslc_stage(ctl: &[u8], code: &[u8]) -> Option<Stage> {
    if let Some(s) = stage_from_code(code) {
        return Some(s);
    }
    // Headerless compute outputs carry a non-zero thread-group size at control +0x748.
    let (x, y, z) = (u32le(ctl, 0x748)?, u32le(ctl, 0x74c)?, u32le(ctl, 0x750)?);
    (x > 0 && y > 0 && z > 0 && !code.starts_with(&GFX_MAGIC)).then_some(Stage::Compute)
}

fn parse_glslc_sections(d: &[u8]) -> Option<Vec<(&[u8], &[u8])>> {
    let count = u32le(d, 0x4c)? as usize;
    if count == 0 || count > 32 || 0x90 + count * 0x90 > d.len() {
        return None;
    }
    let mut secs = Vec::new();
    for i in 0..count {
        let hdr = 0x90 + i * 0x90;
        let sec_size = u32le(d, hdr)? as usize;
        let sec_off = u32le(d, hdr + 4)? as usize;
        let ty = u32le(d, hdr + 8)?;
        if ty != 0 {
            continue;
        }
        let sec = d.get(sec_off..sec_off.checked_add(sec_size)?)?;
        let (ctl_off, code_off, ncode, nctl) = (
            u32le(sec, 0x30)? as usize,
            u32le(sec, 0x34)? as usize,
            u32le(sec, 0x38)? as usize,
            u32le(sec, 0x3c)? as usize,
        );
        let ctl = sec.get(ctl_off..ctl_off.checked_add(nctl)?)?;
        let code = sec.get(code_off..code_off.checked_add(ncode)?)?;
        secs.push((ctl, code));
    }
    (!secs.is_empty()).then_some(secs)
}

/// Converts a container `(ctl, code_area)` into the `[0x50 header + instructions]` slice
/// consumed by [`shader::translate`], stopping at the `SELF_BRANCH` marker (matching `gpu::read_code`).
fn normalize_program(stage: Stage, ctl: &[u8], code_area: &[u8]) -> Option<(Vec<u8>, [u32; 3], u32)> {
    let (body, mut local_size, mut shared_size, prefix_zero_sph) = match stage {
        Stage::Vertex | Stage::Fragment => {
            if !code_area.starts_with(&GFX_MAGIC) || code_area.len() < 0x88 {
                return None;
            }
            (code_area.get(0x30..)?, [0; 3], 0, false)
        }
        Stage::Compute => {
            let start = if code_area.starts_with(&CS_MAGIC) { 0x30 } else { 0 };
            let local = match (u32le(ctl, 0x748), u32le(ctl, 0x74c), u32le(ctl, 0x750)) {
                (Some(x), Some(y), Some(z)) if x > 0 && y > 0 && z > 0 => [x, y, z],
                _ => [1, 1, 1],
            };
            let shared = u32le(ctl, 0x754).unwrap_or(0).next_multiple_of(16);
            (code_area.get(start..)?, local, shared, true)
        }
    };
    let insn_cap = match u32le(ctl, 0x700) {
        Some(c1_off) if (c1_off as usize) > 0x30 && (c1_off as usize) - 0x30 <= body.len() => (c1_off as usize) - 0x30,
        _ => body.len(),
    };
    let body = &body[..insn_cap - (insn_cap % 8)];
    let mut out = if prefix_zero_sph { vec![0u8; 0x50] } else { Vec::new() };
    let insn_start = if prefix_zero_sph { 0 } else { 0x50 };
    if !prefix_zero_sph && body.len() < 0x58 {
        return None;
    }
    let end = body
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .position(|(i, w)| i * 8 + 8 > insn_start && SELF_BRANCH.contains(&u64::from_le_bytes(*w)))
        .map_or(body.len(), |i| i * 8 + 8);
    out.extend_from_slice(&body[..end]);
    if stage != Stage::Compute {
        local_size = [0; 3];
        shared_size = 0;
    }
    Some((out, local_size, shared_size))
}

fn find_first(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn find_all<'a>(hay: &'a [u8], needle: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
    hay.windows(needle.len()).enumerate().filter_map(move |(i, w)| (w == needle).then_some(i))
}

/// Decodes a `Yaz0`-compressed buffer.
pub fn decode_yaz0(src: &[u8]) -> Option<Vec<u8>> {
    if !src.starts_with(b"Yaz0") || src.len() < 16 {
        return None;
    }
    let out_len = u32be(src, 4)? as usize;
    if out_len > MAX_DECOMPRESS_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(out_len);
    let mut si = 16usize;
    while out.len() < out_len {
        let mut h = *src.get(si)?;
        si += 1;
        for _ in 0..8 {
            if h & 0x80 != 0 {
                out.push(*src.get(si)?);
                si += 1;
            } else {
                let b1 = *src.get(si)?;
                let b2 = *src.get(si + 1)?;
                si += 2;
                let dist = (((usize::from(b1 & 0x0f)) << 8) | usize::from(b2)) + 1;
                let mut len = usize::from(b1 >> 4);
                if len != 0 {
                    len += 2;
                } else {
                    len = usize::from(*src.get(si)?) + 0x12;
                    si += 1;
                }
                if dist > out.len() {
                    return None;
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
            if out.len() >= out_len {
                break;
            }
            h <<= 1;
        }
    }
    out.truncate(out_len);
    Some(out)
}

/// Yields `(name, slice)` members of a little-endian `SARC` archive.
pub fn parse_sarc(d: &[u8]) -> Vec<(String, &[u8])> {
    let mut out = Vec::new();
    if !d.starts_with(b"SARC") || d.len() < 0x20 || u16le(d, 6) != Some(0xfeff) {
        return out;
    }
    let (Some(hl), Some(doff)) = (u16le(d, 4).map(usize::from), u32le(d, 12).map(|v| v as usize)) else {
        return out;
    };
    let Some(n) = u16le(d, hl + 6).map(usize::from) else { return out };
    let names = hl + 12 + 16 * n + 8;
    if names > doff || doff > d.len() {
        return out;
    }
    for i in 0..n {
        let e_off = hl + 12 + 16 * i;
        let (Some(attr), Some(s), Some(e)) = (u32le(d, e_off + 4), u32le(d, e_off + 8), u32le(d, e_off + 12)) else {
            break;
        };
        let (s, e) = (s as usize, e as usize);
        if s > e || doff + e > d.len() {
            return Vec::new();
        }
        let name = if (attr >> 24) != 0 {
            let noff = names + ((attr & 0x00ff_ffff) as usize) * 4;
            if let Some(tail) = d.get(noff..) {
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                String::from_utf8_lossy(&tail[..end]).into_owned()
            } else {
                format!("#{i}")
            }
        } else {
            format!("#{i}")
        };
        out.push((name, &d[doff + s..doff + e]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_gfx_code(stage_word: u32, insns: &[u64]) -> Vec<u8> {
        let mut out = vec![0u8; 0x30 + 0x50];
        out[0..4].copy_from_slice(&GFX_MAGIC);
        out[0x30..0x34].copy_from_slice(&stage_word.to_le_bytes());
        for &w in insns {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn minimal_ctl(code_len: usize) -> Vec<u8> {
        let mut ctl = vec![0u8; 0x880];
        let ctl_len = ctl.len() as u32;
        ctl[0..4].copy_from_slice(&CTL_MAGIC);
        ctl[0x20..0x24].copy_from_slice(&ctl_len.to_le_bytes());
        ctl[0x704..0x708].copy_from_slice(&(code_len as u32).to_le_bytes());
        ctl
    }

    fn build_bnsh(stage_idx: usize, ctl: &[u8], code: &[u8]) -> Vec<u8> {
        let pvar = 0x100usize;
        let prog = 0x140usize;
        let sc = 0x180usize;
        let pctl = 0x200usize;
        let pcode = pctl + ctl.len();
        let mut d = vec![0u8; pcode + code.len()];
        d[0..8].copy_from_slice(&BNSH_MAGIC);
        d[0x60..0x64].copy_from_slice(b"grsc");
        d[0x7c..0x80].copy_from_slice(&1u32.to_le_bytes());
        d[0x80..0x88].copy_from_slice(&(pvar as u64).to_le_bytes());
        d[pvar + 0x10..pvar + 0x18].copy_from_slice(&(prog as u64).to_le_bytes());
        d[prog + 8 + stage_idx * 8..prog + 16 + stage_idx * 8].copy_from_slice(&(sc as u64).to_le_bytes());
        d[sc + 8..sc + 16].copy_from_slice(&(pctl as u64).to_le_bytes());
        d[sc + 16..sc + 24].copy_from_slice(&(pcode as u64).to_le_bytes());
        d[sc + 24..sc + 28].copy_from_slice(&(code.len() as u32).to_le_bytes());
        d[sc + 28..sc + 32].copy_from_slice(&(ctl.len() as u32).to_le_bytes());
        d[pctl..pcode].copy_from_slice(ctl);
        d[pcode..].copy_from_slice(code);
        d
    }

    fn wrap_sarc(name: &str, member: &[u8]) -> Vec<u8> {
        let hl = 0x14usize;
        let name_bytes = name.as_bytes();
        let padded_name = (name_bytes.len() + 1).next_multiple_of(4);
        let sfat = hl;
        let sfnt = sfat + 12 + 16;
        let doff = (sfnt + 8 + padded_name).next_multiple_of(16);
        let mut out = vec![0u8; doff + member.len()];
        let total = out.len() as u32;
        out[0..4].copy_from_slice(b"SARC");
        out[4..6].copy_from_slice(&(hl as u16).to_le_bytes());
        out[6..8].copy_from_slice(&0xfeffu16.to_le_bytes());
        out[8..12].copy_from_slice(&total.to_le_bytes());
        out[12..16].copy_from_slice(&(doff as u32).to_le_bytes());
        out[sfat..sfat + 4].copy_from_slice(b"SFAT");
        out[sfat + 4..sfat + 6].copy_from_slice(&12u16.to_le_bytes());
        out[sfat + 6..sfat + 8].copy_from_slice(&1u16.to_le_bytes());
        let entry = sfat + 12;
        out[entry + 4..entry + 8].copy_from_slice(&(1u32 << 24).to_le_bytes());
        out[entry + 12..entry + 16].copy_from_slice(&(member.len() as u32).to_le_bytes());
        out[sfnt..sfnt + 4].copy_from_slice(b"SFNT");
        out[sfnt + 4..sfnt + 6].copy_from_slice(&8u16.to_le_bytes());
        out[sfnt + 8..sfnt + 8 + name_bytes.len()].copy_from_slice(name_bytes);
        out[doff..].copy_from_slice(member);
        out
    }

    fn encode_yaz0_literals(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::from(b"Yaz0".as_slice());
        out.extend_from_slice(&(raw.len() as u32).to_be_bytes());
        out.extend_from_slice(&[0u8; 8]);
        for chunk in raw.chunks(8) {
            out.push(0xff);
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn extract_bnsh_inside_sarc_and_yaz0() {
        const EXIT: u64 = 0xe300_0000_0007_000f;
        const SCHED: u64 = 0;
        let code = minimal_gfx_code(0x0461, &[SCHED, EXIT, SELF_BRANCH[0]]);
        let ctl = minimal_ctl(code.len());
        let bnsh = build_bnsh(0, &ctl, &code);
        let sarc = wrap_sarc("test.bfsha", &bnsh);
        let yaz0 = encode_yaz0_literals(&sarc);

        let mut collector = Collector::new();
        collector.scan_blob("pack.szs", &yaz0);
        assert_eq!(collector.report.raw_found, 1);
        assert_eq!(collector.report.raw_unique, 1);
        let progs = collector.translate_all();
        assert_eq!(progs.len(), 2); // Vertex depth (-1..1 and 0..1 variants)
        assert_eq!(collector.report.failed, 0);
    }

    #[test]
    fn extract_bahs_and_glslc() {
        const EXIT: u64 = 0xe300_0000_0007_000f;
        let ps = minimal_gfx_code(5 << 10, &[0, EXIT, SELF_BRANCH[0]]);
        let ctl = minimal_ctl(ps.len());

        // Synthetic BAHS (sharcb) with one fragment entry.
        let region = 0x1000usize;
        let mut bahs = vec![0u8; region + ps.len()];
        bahs[0..4].copy_from_slice(b"BAHS");
        bahs[0x18..0x1c].copy_from_slice(&(ps.len() as u32).to_le_bytes());
        bahs[0x1c..0x20].copy_from_slice(&(region as u32).to_le_bytes());
        let a = 0x100usize;
        let c = 0x200usize;
        bahs[a + 8..a + 12].copy_from_slice(&(ctl.len() as u32).to_le_bytes());
        bahs[a + 12..a + 16].copy_from_slice(&((c - a) as i32).to_le_bytes());
        bahs[c..c + ctl.len()].copy_from_slice(&ctl);
        bahs[region..].copy_from_slice(&ps);

        // Synthetic single-stage GLSLC output.
        let mut glslc = vec![0u8; 0x80 + ctl.len() + ps.len()];
        glslc[0..4].copy_from_slice(&GLSLC_MAGIC);
        let total = glslc.len() as u32;
        glslc[0x44..0x48].copy_from_slice(&total.to_le_bytes());
        glslc[0x80..0x80 + ctl.len()].copy_from_slice(&ctl);
        glslc[0x80 + ctl.len()..].copy_from_slice(&ps);

        let mut collector = Collector::new();
        collector.scan_blob("common.sharcb", &bahs);
        collector.scan_blob("main", &glslc);
        assert_eq!(collector.report.raw_found, 2);
        assert_eq!(collector.report.raw_unique, 1); // deduplicated across containers
        let progs = collector.translate_all();
        assert_eq!(progs.len(), 1);
        assert_eq!(progs[0].stage, CoreStage::Fragment);
    }

    #[test]
    fn extract_fragment_emits_only_default_float_variant() {
        const EXIT: u64 = 0xe300_0000_0007_000f;
        let mut ps = minimal_gfx_code(5 << 10, &[0, EXIT, SELF_BRANCH[0]]);
        // Enable all eight render targets: extraction still translates one default-float variant.
        ps[0x30 + 0x48..0x30 + 0x4c].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        let ctl = minimal_ctl(ps.len());

        let mut glslc = vec![0u8; 0x80 + ctl.len() + ps.len()];
        glslc[0..4].copy_from_slice(&GLSLC_MAGIC);
        let total = glslc.len() as u32;
        glslc[0x44..0x48].copy_from_slice(&total.to_le_bytes());
        glslc[0x80..0x80 + ctl.len()].copy_from_slice(&ctl);
        glslc[0x80 + ctl.len()..].copy_from_slice(&ps);

        let mut collector = Collector::new();
        collector.scan_blob("frag", &glslc);
        let progs = collector.translate_all();
        assert_eq!(progs.len(), 1);
        assert_eq!(progs[0].stage, CoreStage::Fragment);
        assert_eq!(progs[0].variant, 0);

        let normalized = &ps[0x30..];
        let expected =
            shader::translate(Stage::Fragment, normalized, &Options { descriptor_set: 1, ..Default::default() })
                .unwrap();
        assert_eq!(progs[0].spirv, expected.spirv);
        assert_eq!(progs[0].spv_hash, spv_hash(&expected.spirv));
    }

    #[test]
    fn extract_bnsh_compute_workgroup_and_shared() {
        const EXIT: u64 = 0xe300_0000_0007_000f;
        let mut cs = vec![0u8; 0x30];
        cs[0..4].copy_from_slice(&CS_MAGIC);
        for &w in &[0u64, EXIT, SELF_BRANCH[0]] {
            cs.extend_from_slice(&w.to_le_bytes());
        }
        let mut ctl = minimal_ctl(cs.len());
        ctl[0x748..0x74c].copy_from_slice(&8u32.to_le_bytes());
        ctl[0x74c..0x750].copy_from_slice(&4u32.to_le_bytes());
        ctl[0x750..0x754].copy_from_slice(&1u32.to_le_bytes());
        ctl[0x754..0x758].copy_from_slice(&20u32.to_le_bytes());

        let bnsh = build_bnsh(5, &ctl, &cs);
        let mut collector = Collector::new();
        collector.scan_blob("comp.bfsha", &bnsh);
        assert_eq!(collector.extracted().len(), 1);
        assert_eq!(collector.extracted()[0].stage, Stage::Compute);
        assert_eq!(collector.extracted()[0].local_size, [8, 4, 1]);
        assert_eq!(collector.extracted()[0].shared_size, 32);
        let progs = collector.translate_all();
        assert_eq!(progs.len(), 1);
        assert_eq!(progs[0].stage, CoreStage::Compute);
    }
}
