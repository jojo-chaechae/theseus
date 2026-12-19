//! Programs compiled ahead of time for the target GPU, with configurable miss fallback.
//!
//! Offline extraction (`theseus shaders` / `theseus build`) populates `<shaders>/spv/<hash>.<stage>.spv`
//! and target compilers (e.g. `tools/ps4_shaders.py` / `opengnm-psbc`) compile them into
//! `<shaders>/<mode>/<hash>.<stage>.sb`. `THESEUS_SHADER_FALLBACK` selects runtime behavior on a
//! cache miss (`compile`, `miss`, or `strict`).
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "host")]
use shaders::Store;
pub use shaders::spv_hash as hash;
use shaders::{FallbackPolicy, Stage as CoreStage, write_creating};
use switch1_gpu::shader::Stage;
#[cfg(not(feature = "host"))]
use switch1_gpu::shader::{self, Options};

use crate::gpu::fatal;

/// A translated program, and its binary for this console's GPU when the cache has it.
#[cfg(not(feature = "host"))]
pub struct Program {
    pub shader: shader::Shader,
    pub hash: u64,
    pub binary: Option<Arc<[u8]>>,
}

/// A program read from guest memory before, with the options it was translated with.
#[cfg(not(feature = "host"))]
struct Known {
    stage: Stage,
    opts: Options,
    code: Vec<u8>,
    program: usize,
}

#[derive(Default)]
pub struct Cache {
    #[cfg(not(feature = "host"))]
    known: HashMap<u64, Vec<Known>>,
    #[cfg(not(feature = "host"))]
    programs: Vec<Program>,
    /// Each SPIR-V seen, by hash: its binary, or none when the cache lacks it. The same code
    /// at another address, or translated again, is looked up and reported once.
    binaries: HashMap<u64, Option<Arc<[u8]>>>,
    dir: Option<PathBuf>,
}

unsafe extern "C" {
    fn beside_image(out: *mut c_char, size: usize, name: *const c_char);
    #[cfg(not(feature = "host"))]
    fn pal_gpu_neo() -> i32;
}

/// The name the compiler gives the stage.
#[cfg(not(feature = "host"))]
fn stage_name(stage: Stage) -> &'static str {
    core_stage(stage).as_str()
}

fn core_stage(stage: Stage) -> CoreStage {
    match stage {
        Stage::Vertex => CoreStage::Vertex,
        Stage::Fragment => CoreStage::Fragment,
        Stage::Compute => CoreStage::Compute,
    }
}

fn fallback_policy() -> FallbackPolicy {
    let default =
        if cfg!(feature = "host") { FallbackPolicy::RuntimeCompile } else { FallbackPolicy::RecordMissAndSkip };
    FallbackPolicy::from_env(default).unwrap_or_else(|e| fatal(e))
}

/// The empty program header a compute program is translated with.
#[cfg(not(feature = "host"))]
const COMPUTE_HEADER: usize = 0x50;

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
    #[cfg(not(feature = "host"))]
    pub fn program(&mut self, stage: Stage, va: u64, opts: &Options) -> &Program {
        if let Some(i) = self.unchanged(stage, va, opts) {
            return &self.programs[i];
        }
        // A compute program has no header: it gets an empty one, as the renderer gives it.
        let code = if stage == Stage::Compute {
            let mut code = vec![0u8; COMPUTE_HEADER];
            code.extend(crate::gpu::read_code(va, 0));
            code
        } else {
            crate::gpu::read_program(va)
        };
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
        self.known.entry(va).or_default().push(Known { stage, opts: opts.clone(), code, program });
        &self.programs[program]
    }

    /// Returns SPIR-V words for a host Vulkan module using the AOT store and configured fallback.
    #[cfg(feature = "host")]
    pub fn spv_module(&mut self, stage: Stage, spirv: &[u32]) -> Option<Vec<u32>> {
        let key = hash(spirv);
        if let Some(cached) = self.binaries.get(&key) {
            return cached.as_deref().and_then(|b| shaders::bytes_to_words(b).ok());
        }
        let store = Store::new(self.dir());
        if let Ok(Some(words)) = store.load_spv(key, core_stage(stage)) {
            if self.binaries.values().all(Option::is_none) {
                eprintln!("theseus: switch1: gpu: AOT SPIR-V shaders from {}", store.spv_dir().display());
            }
            let bytes: Arc<[u8]> = shaders::words_to_bytes(&words).into();
            self.binaries.insert(key, Some(bytes));
            return Some(words);
        }
        let policy = fallback_policy();
        let miss_path = store.miss_path(key, core_stage(stage));
        let bytes = shaders::words_to_bytes(spirv);
        match policy {
            FallbackPolicy::RuntimeCompile => {
                let _ = write_creating(&miss_path, &bytes);
                let arc: Arc<[u8]> = bytes.into();
                self.binaries.insert(key, Some(arc));
                Some(spirv.to_vec())
            }
            FallbackPolicy::RecordMissAndSkip => {
                let _ = write_creating(&miss_path, &bytes);
                eprintln!("theseus: switch1: gpu: skipped uncached {stage:?} shader {key:016x}");
                self.binaries.insert(key, None);
                None
            }
            FallbackPolicy::StrictAot => {
                let _ = write_creating(&miss_path, &bytes);
                fatal(format!("missing AOT {stage:?} shader {key:016x} (wrote {})", miss_path.display()));
            }
        }
    }

    /// Return aligned words for a native module. Record a miss only once per run.
    #[cfg(all(feature = "renderer", not(feature = "host")))]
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
            || !data.len().is_multiple_of(4)
            || &data[36..40] != b"Shdr"
            || data[44] != kind
            || data[47] != mode
            || 52 + 4 * usize::from(data[45]) >= data.len()
        {
            fatal(format!("invalid compiled {stage:?} shader {key:016x}"));
        }
        Some(data.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect())
    }

    /// The binary for SPIR-V `hash` from the cache; without one, handle per [`FallbackPolicy`].
    #[cfg(not(feature = "host"))]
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
        let policy = fallback_policy();
        if policy == FallbackPolicy::RuntimeCompile {
            fatal("runtime SPIR-V compilation is unavailable on this target".to_string());
        }
        // The hash covers the translated output types, so each typed variant gets its own miss
        // file and compiled binary.
        let path = self.dir().join("miss").join(format!("{hash:016x}.{name}.spv"));
        let bytes = shaders::words_to_bytes(spirv);
        match write_creating(&path, &bytes) {
            Ok(()) => eprintln!("theseus: switch1: gpu: no {mode} binary for {}", path.display()),
            Err(e) => eprintln!("theseus: switch1: gpu: no {mode} binary for {}: {e}", path.display()),
        }
        if policy == FallbackPolicy::StrictAot {
            fatal(format!("missing AOT {mode} binary for {}", path.display()));
        }
        None
    }

    /// A program read at `va` before whose code is still there.
    #[cfg(not(feature = "host"))]
    fn unchanged(&self, stage: Stage, va: u64, opts: &Options) -> Option<usize> {
        self.known.get(&va)?.iter().find_map(|k| {
            let skip = if stage == Stage::Compute { COMPUTE_HEADER } else { 0 };
            let len = (k.code.len() - skip) as u64;
            if k.stage != stage || k.opts != *opts || crate::gpu::mapped(va, len) != len {
                return None;
            }
            // SAFETY: mapped guest memory.
            let now = unsafe { std::slice::from_raw_parts(crate::gpu::translate(va, len), len as usize) };
            (now == &k.code[skip..]).then_some(k.program)
        })
    }
}
