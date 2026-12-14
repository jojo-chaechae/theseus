//! Platform-neutral AOT shader store, hashing, and runtime fallback policy.
//!
//! Source packs extract platform-specific shader binaries and translate them to SPIR-V. This crate
//! manages the canonical SPIR-V store (`spv/<hash>.<stage>.spv`), index records, and the policy for
//! shaders not found in a precompiled store. Target backends consume the SPIR-V modules from here.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Pipeline stage of a translated shader module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

impl Stage {
    /// Canonical stage file name matching compiler CLI flags and cache filenames.
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Vertex => "vertex",
            Stage::Fragment => "fragment",
            Stage::Compute => "compute",
        }
    }

    /// Parses a stage name produced by [`Stage::as_str`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "vertex" => Some(Stage::Vertex),
            "fragment" => Some(Stage::Fragment),
            "compute" => Some(Stage::Compute),
            _ => None,
        }
    }
}

/// What the runtime does when a shader is not available in precompiled form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// Translate and compile with the host GPU driver (e.g., Vulkan SPIR-V / Metal source).
    RuntimeCompile,
    /// Record the missing SPIR-V into `miss/` for offline compilation and skip the draw.
    RecordMissAndSkip,
    /// Require all shaders ahead of time; fail loudly if a precompiled shader is missing.
    StrictAot,
}

impl FallbackPolicy {
    /// Reads `THESEUS_SHADER_FALLBACK` (`compile`, `miss`, `strict`), falling back to `default`.
    pub fn from_env(default: Self) -> Result<Self, String> {
        match std::env::var("THESEUS_SHADER_FALLBACK") {
            Ok(v) => match v.as_str() {
                "compile" | "jit" => Ok(FallbackPolicy::RuntimeCompile),
                "miss" | "skip" => Ok(FallbackPolicy::RecordMissAndSkip),
                "strict" | "fatal" | "aot" => Ok(FallbackPolicy::StrictAot),
                _ => Err(format!("unknown THESEUS_SHADER_FALLBACK '{v}' (expected compile, miss, or strict)")),
            },
            Err(std::env::VarError::NotPresent) => Ok(default),
            Err(e) => Err(format!("THESEUS_SHADER_FALLBACK: {e}")),
        }
    }
}

/// FNV-1a 64-bit hash over the little-endian byte encoding of a SPIR-V word stream.
pub fn spv_hash(spirv: &[u32]) -> u64 {
    spirv
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// Returns the first 16 hex digits of SHA-256 over `data` (used for tool/compiler stamps).
pub fn sha256_prefix16(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    format!("{:08x}{:08x}", h[0], h[1])
}

/// A translated SPIR-V program ready for the AOT shader store.
#[derive(Clone, Debug)]
pub struct TranslatedProgram {
    pub guest_key: u64,
    pub variant: u32,
    pub stage: Stage,
    pub spv_hash: u64,
    pub spirv: Vec<u32>,
    pub source: String,
}

/// Summary statistics from populating an AOT SPIR-V store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub unique_spirv: usize,
    pub written_spirv: usize,
    pub index_entries: usize,
}

type IndexMap = BTreeMap<(u64, Stage, u32), (u64, String)>;

/// A directory storing translated SPIR-V modules (`spv/<hash>.<stage>.spv`) and an `index.tsv`
/// mapping `(guest_key, stage, variant)` to `spv_hash`.
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn spv_dir(&self) -> PathBuf {
        self.root.join("spv")
    }

    pub fn miss_dir(&self) -> PathBuf {
        self.root.join("miss")
    }

    pub fn spv_path(&self, hash: u64, stage: Stage) -> PathBuf {
        self.spv_dir().join(format!("{hash:016x}.{}.spv", stage.as_str()))
    }

    pub fn miss_path(&self, hash: u64, stage: Stage) -> PathBuf {
        self.miss_dir().join(format!("{hash:016x}.{}.spv", stage.as_str()))
    }

    /// Writes translated programs into `spv/` (deduplicated by `spv_hash` and `stage`) and
    /// merges their entries into `index.tsv`.
    pub fn insert_all(&self, programs: &[TranslatedProgram]) -> io::Result<StoreStats> {
        let spv_dir = self.spv_dir();
        fs::create_dir_all(&spv_dir)?;

        let mut index = self.read_index()?;
        let mut unique = BTreeMap::<(u64, Stage), &TranslatedProgram>::new();
        for p in programs {
            unique.entry((p.spv_hash, p.stage)).or_insert(p);
            index.insert((p.guest_key, p.stage, p.variant), (p.spv_hash, p.source.clone()));
        }

        let mut written = 0usize;
        for (&(hash, stage), prog) in &unique {
            let path = self.spv_path(hash, stage);
            if path.is_file() {
                continue;
            }
            let bytes = words_to_bytes(&prog.spirv);
            fs::write(&path, &bytes)?;
            written += 1;
        }

        self.write_index(&index)?;
        Ok(StoreStats { unique_spirv: unique.len(), written_spirv: written, index_entries: index.len() })
    }

    /// Lists all `(hash, stage, path)` entries currently in `spv/`.
    pub fn list_spv(&self) -> io::Result<Vec<(u64, Stage, PathBuf)>> {
        let dir = self.spv_dir();
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
            if path.extension().and_then(|e| e.to_str()) != Some("spv") {
                continue;
            }
            let Some((hex, st)) = stem.split_once('.') else { continue };
            let Ok(hash) = u64::from_str_radix(hex, 16) else { continue };
            let Some(stage) = Stage::from_name(st) else { continue };
            out.push((hash, stage, path));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(out)
    }

    /// Reads an AOT-stored SPIR-V module as native-endian `u32` words.
    pub fn load_spv(&self, hash: u64, stage: Stage) -> io::Result<Option<Vec<u32>>> {
        let path = self.spv_path(hash, stage);
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes_to_words(&bytes)?)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("index.tsv")
    }

    fn read_index(&self) -> io::Result<IndexMap> {
        let mut map = BTreeMap::new();
        let text = match fs::read_to_string(self.index_path()) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(map),
            Err(e) => return Err(e),
        };
        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.splitn(5, '\t');
            let (Some(g), Some(st), Some(v), Some(h)) = (cols.next(), cols.next(), cols.next(), cols.next()) else {
                continue;
            };
            let src = cols.next().unwrap_or("");
            if let (Ok(guest_key), Some(stage), Ok(variant), Ok(spv_hash)) =
                (u64::from_str_radix(g, 16), Stage::from_name(st), v.parse::<u32>(), u64::from_str_radix(h, 16))
            {
                map.insert((guest_key, stage, variant), (spv_hash, src.to_string()));
            }
        }
        Ok(map)
    }

    fn write_index(&self, map: &IndexMap) -> io::Result<()> {
        let mut out = String::from("# guest_key\tstage\tvariant\tspv_hash\tsource\n");
        for (&(guest_key, stage, variant), (spv_hash, source)) in map {
            out.push_str(&format!("{guest_key:016x}\t{}\t{variant}\t{spv_hash:016x}\t{source}\n", stage.as_str()));
        }
        fs::write(self.index_path(), out)
    }
}

/// Converts SPIR-V words to little-endian bytes.
pub fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Parses little-endian SPIR-V bytes into aligned `u32` words.
pub fn bytes_to_words(bytes: &[u8]) -> io::Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "SPIR-V byte length is not a multiple of 4"));
    }
    Ok(bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect())
}

/// Writes `path`, creating parent directories when missing. Safe on targets where `create_dir_all`
/// on an existing directory returns `EEXIST`.
pub fn write_creating(path: &Path, bytes: &[u8]) -> io::Result<()> {
    match fs::write(path, bytes) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if let Some(dir) = path.parent() {
                let _ = fs::create_dir_all(dir);
            }
            fs::write(path, bytes)
        }
        r => r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_round_trip_dedup() {
        let dir = std::env::temp_dir().join(format!("theseus-shaders-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::new(&dir);
        let words = vec![0x0723_0203u32, 0x0001_0300, 0, 1, 0];
        let h = spv_hash(&words);
        let stats = store
            .insert_all(&[
                TranslatedProgram {
                    guest_key: 0x1111,
                    variant: 0,
                    stage: Stage::Vertex,
                    spv_hash: h,
                    spirv: words.clone(),
                    source: "a.bnsh".into(),
                },
                TranslatedProgram {
                    guest_key: 0x2222,
                    variant: 0,
                    stage: Stage::Vertex,
                    spv_hash: h,
                    spirv: words.clone(),
                    source: "b.bnsh".into(),
                },
            ])
            .unwrap();
        assert_eq!(stats.unique_spirv, 1);
        assert_eq!(stats.written_spirv, 1);
        assert_eq!(stats.index_entries, 2);
        assert_eq!(store.load_spv(h, Stage::Vertex).unwrap().as_deref(), Some(words.as_slice()));
        let listed = store.list_spv().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].0, h);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fallback_policy_env_parsing() {
        let prev = std::env::var_os("THESEUS_SHADER_FALLBACK");
        // SAFETY: unit test binary isolates or restores env var cleanly.
        unsafe {
            std::env::remove_var("THESEUS_SHADER_FALLBACK");
            assert_eq!(FallbackPolicy::from_env(FallbackPolicy::StrictAot).unwrap(), FallbackPolicy::StrictAot);
            std::env::set_var("THESEUS_SHADER_FALLBACK", "compile");
            assert_eq!(FallbackPolicy::from_env(FallbackPolicy::StrictAot).unwrap(), FallbackPolicy::RuntimeCompile);
            std::env::set_var("THESEUS_SHADER_FALLBACK", "miss");
            assert_eq!(
                FallbackPolicy::from_env(FallbackPolicy::RuntimeCompile).unwrap(),
                FallbackPolicy::RecordMissAndSkip
            );
            std::env::set_var("THESEUS_SHADER_FALLBACK", "strict");
            assert_eq!(FallbackPolicy::from_env(FallbackPolicy::RuntimeCompile).unwrap(), FallbackPolicy::StrictAot);
            std::env::set_var("THESEUS_SHADER_FALLBACK", "bogus");
            assert!(FallbackPolicy::from_env(FallbackPolicy::RuntimeCompile).is_err());
            match prev {
                Some(v) => std::env::set_var("THESEUS_SHADER_FALLBACK", v),
                None => std::env::remove_var("THESEUS_SHADER_FALLBACK"),
            }
        }
    }
}
