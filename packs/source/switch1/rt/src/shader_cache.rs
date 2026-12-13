//! Programs compiled ahead of time for the console's GPU.
//!
//! The console translates each program to SPIR-V as the host renderer does, but does not compile
//! SPIR-V itself: tools/ps4_shaders.py compiles it on the PC, once per GPU mode, into
//! `shaders/<mode>/<hash>.<stage>.sb` beside the image, where `<hash>` names the SPIR-V. A program
//! whose binary is not there has its SPIR-V written to `shaders/miss/<hash>.<stage>.spv`, which the
//! tool fetches and compiles for the next run.
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use switch1_gpu::shader::{self, Options, Stage};

use crate::gpu::fatal;

/// A translated program, and its binary for this console's GPU when the cache has it.
pub struct Program {
    pub shader: shader::Shader,
    pub hash: u64,
    pub binary: Option<Arc<[u8]>>,
}

/// A program read from guest memory before, with the options it was translated with.
struct Known {
    opts: Options,
    code: Vec<u8>,
    program: usize,
}

#[derive(Default)]
pub struct Cache {
    known: HashMap<u64, Vec<Known>>,
    programs: Vec<Program>,
    /// Each SPIR-V seen, by hash: its binary, or none when the cache lacks it. The same code
    /// at another address, or translated again, is looked up and reported once.
    binaries: HashMap<u64, Option<Arc<[u8]>>>,
    dir: Option<PathBuf>,
}

unsafe extern "C" {
    fn beside_image(out: *mut c_char, size: usize, name: *const c_char);
    fn pal_gpu_neo() -> i32;
}

/// The name the compiler gives the stage.
fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex => "vertex",
        Stage::Fragment => "fragment",
        Stage::Compute => "compute",
    }
}

/// FNV-1a over the SPIR-V's bytes.
pub fn hash(spirv: &[u32]) -> u64 {
    spirv
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

impl Cache {
    fn dir(&mut self) -> &PathBuf {
        self.dir.get_or_insert_with(|| {
            let mut out = [0 as c_char; 4096];
            // SAFETY: the buffer's size is passed; the name is a C string.
            unsafe { beside_image(out.as_mut_ptr(), out.len(), c"shaders".as_ptr()) };
            // SAFETY: beside_image wrote a terminated string.
            PathBuf::from(unsafe { CStr::from_ptr(out.as_ptr()) }.to_string_lossy().into_owned())
        })
    }

    /// The program at `va` translated for `stage` with `opts`, from guest memory or as it was.
    pub fn program(&mut self, stage: Stage, va: u64, opts: &Options) -> &Program {
        if let Some(i) = self.unchanged(va, opts) {
            return &self.programs[i];
        }
        let code = crate::gpu::read_program(va);
        let translated = shader::translate(stage, &code, opts)
            .unwrap_or_else(|e| fatal(format!("the {stage:?} program at {va:#x}: {e}")));
        let hash = hash(&translated.spirv);
        let name = stage_name(stage);
        let binary = match self.binaries.get(&hash) {
            Some(b) => b.clone(),
            None => {
                let b = self.load(hash, name, &translated.spirv);
                self.binaries.insert(hash, b.clone());
                b
            }
        };
        let program = self.programs.len();
        self.programs.push(Program { shader: translated, hash, binary });
        self.known.entry(va).or_default().push(Known { opts: opts.clone(), code, program });
        &self.programs[program]
    }

    /// Return aligned words for a native module. Record a miss only once per run.
    #[cfg(feature = "renderer")]
    pub fn module(&mut self, stage: Stage, spirv: &[u32]) -> Option<Vec<u32>> {
        let key = hash(spirv);
        if !self.binaries.contains_key(&key) {
            let binary = self.load(key, stage_name(stage), spirv);
            self.binaries.insert(key, binary);
        }
        let data = self.binaries[&key].as_ref()?;
        // opengnm-psbc puts GnmShaderFileHeader after a 36-byte container header.
        let kind = match stage {
            Stage::Vertex => 1,
            Stage::Fragment => 2,
            Stage::Compute => 4,
        };
        // SAFETY: the process GPU mode is fixed at launch.
        let mode = if unsafe { pal_gpu_neo() } != 0 { 2 } else { 1 };
        if data.len() < 56
            || data.len() % 4 != 0
            || &data[36..40] != b"Shdr"
            || data[44] != kind
            || data[47] != mode
            || 52 + 4 * usize::from(data[45]) >= data.len()
        {
            fatal(format!("invalid compiled {stage:?} shader {key:016x}"));
        }
        Some(data.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect())
    }

    /// The binary for SPIR-V `hash` from the cache; without one, the SPIR-V goes to `miss/`.
    fn load(&mut self, hash: u64, name: &str, spirv: &[u32]) -> Option<Arc<[u8]>> {
        // SAFETY: no arguments.
        let mode = if unsafe { pal_gpu_neo() } != 0 { "neo" } else { "base" };
        let dir = self.dir().join(mode);
        if let Ok(b) = std::fs::read(dir.join(format!("{hash:016x}.{name}.sb"))) {
            if self.binaries.values().all(Option::is_none) {
                eprintln!("theseus: switch1: gpu: compiled shaders from {}", dir.display());
            }
            return Some(b.into());
        }
        let path = self.dir().join("miss").join(format!("{hash:016x}.{name}.spv"));
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        match write_creating(&path, &bytes) {
            Ok(()) => eprintln!("theseus: switch1: gpu: no {mode} binary for {}", path.display()),
            Err(e) => eprintln!("theseus: switch1: gpu: no {mode} binary for {}: {e}", path.display()),
        }
        None
    }

    /// A program read at `va` before whose code is still there.
    fn unchanged(&self, va: u64, opts: &Options) -> Option<usize> {
        self.known.get(&va)?.iter().find_map(|k| {
            let len = k.code.len() as u64;
            if k.opts != *opts || crate::gpu::mapped(va, len) != len {
                return None;
            }
            // SAFETY: mapped guest memory.
            let now = unsafe { std::slice::from_raw_parts(crate::gpu::translate(va, len), len as usize) };
            (now == k.code).then_some(k.program)
        })
    }
}

/// Writes `path`, making its folder when it is missing. `create_dir_all` alone fails on the
/// console when the folder exists (EEXIST, then a directory check that fails).
fn write_creating(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match std::fs::write(path, bytes) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            std::fs::write(path, bytes)
        }
        r => r,
    }
}
