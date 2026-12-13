//! Programs compiled ahead of time for the console's GPU.
//!
//! The console translates each program to SPIR-V as the host renderer does, but does not compile
//! SPIR-V itself: tools/ps4-shaders.py compiles it on the PC, once per GPU mode, into
//! `shaders/<mode>/<hash>.<stage>.sb` beside the image, where `<hash>` names the SPIR-V. A program
//! whose binary is not there has its SPIR-V written to `shaders/miss/<hash>.<stage>.spv`, which the
//! tool fetches and compiles for the next run.
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::path::PathBuf;

use switch1_gpu::shader::{self, Options, Stage};

use crate::gpu::fatal;

/// A translated program, and its binary for this console's GPU when the cache has it.
pub struct Program {
    pub shader: shader::Shader,
    pub hash: u64,
    pub binary: Option<Vec<u8>>,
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
    dir: Option<PathBuf>,
    hits: u32,
    misses: u32,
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
        // SAFETY: no arguments.
        let mode = if unsafe { pal_gpu_neo() } != 0 { "neo" } else { "base" };
        let dir = self.dir().clone();
        let binary = std::fs::read(dir.join(mode).join(format!("{hash:016x}.{name}.sb"))).ok();
        if binary.is_some() {
            self.hits += 1;
            if self.hits == 1 {
                eprintln!("theseus: switch1: gpu: compiled shaders from {}", dir.join(mode).display());
            }
        } else {
            self.misses += 1;
            let miss = dir.join("miss");
            let path = miss.join(format!("{hash:016x}.{name}.spv"));
            let bytes: Vec<u8> = translated.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            match std::fs::create_dir_all(&miss).and_then(|_| std::fs::write(&path, bytes)) {
                Ok(()) => eprintln!("theseus: switch1: gpu: no {mode} binary for {}", path.display()),
                Err(e) => {
                    eprintln!("theseus: switch1: gpu: no {mode} binary for {hash:016x}.{name}; {}: {e}", path.display())
                }
            }
        }
        let program = self.programs.len();
        self.programs.push(Program { shader: translated, hash, binary });
        self.known.entry(va).or_default().push(Known { opts: opts.clone(), code, program });
        &self.programs[program]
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
