//! Programs an NVN replace backend binds (runtime/nvn_gnm.c): NVN program stages translated
//! as the renderer translates them, and the resources the backend has to provide for them.
use switch1_gpu::shader::{self, AttribType, Options, OutputType, Stage, TEXTURE_CBUF};

use crate::gpu::{fatal, read_program};

/// What a translated program reads, for the backend to bind.
#[repr(C)]
pub struct NvnShaderInfo {
    /// The SPIR-V's hash, which names its compiled binary.
    pub hash: u64,
    /// Constant buffers read (bit n: hardware slot n), generic inputs and outputs.
    pub cbufs: u32,
    pub inputs: u32,
    pub outputs: u32,
    pub textures: u32,
    pub storage: u32,
    pub depth: u32,
    /// Per texture: the constant buffer holding its handle (`u32::MAX`: the texture constant
    /// buffer) and the handle's byte offset there.
    pub texture_cbuf: [u32; shader::TEXTURES as usize],
    pub texture_offset: [u32; shader::TEXTURES as usize],
    /// Per storage buffer: the byte offset of its descriptor in constant buffer 0.
    pub storage_offset: [u32; shader::STORAGE as usize],
    /// Bytes from the start of each constant buffer it can read; `u32::MAX` when a computed
    /// index reaches any of it.
    pub cbuf_reach: [u32; shader::CBUFS as usize],
    /// Per texture: a second constant buffer word its handle is ORed with (the sampler half
    /// of a bindless handle), as buffer << 16 | byte offset; `u32::MAX` none.
    pub texture_or: [u32; shader::TEXTURES as usize],
}

fn attrib(t: u8) -> AttribType {
    match t {
        0 => AttribType::Float,
        1 => AttribType::Sint,
        2 => AttribType::Uint,
        _ => fatal(format!("NVN attribute type {t}")),
    }
}

fn output(t: u8) -> OutputType {
    match t {
        0 => OutputType::Float,
        1 => OutputType::Unorm16,
        2 => OutputType::Sint,
        3 => OutputType::Uint,
        _ => fatal(format!("NVN output type {t}")),
    }
}

fn stage(kind: u32, code: u64) -> Stage {
    match kind {
        1 => Stage::Vertex,
        5 => Stage::Fragment,
        _ => fatal(format!("NVN program type {kind} at {code:#x}")),
    }
}

/// The options the renderer translates a stage with (ops.rs), so hashes name the same binaries.
///
/// # Safety
/// `attribs` and `outputs` point at 32 and 8 entries.
unsafe fn options(stage: Stage, attribs: *const u8, outputs: *const u8, depth_minus_one_to_one: u32) -> Options {
    // SAFETY: the caller passes arrays of 32 and 8 entries.
    let (attribs, outputs) =
        unsafe { (std::slice::from_raw_parts(attribs, 32), std::slice::from_raw_parts(outputs, 8)) };
    Options {
        descriptor_set: if stage == Stage::Vertex { 0 } else { 1 },
        attribs: std::array::from_fn(|i| attrib(attribs[i])),
        outputs: std::array::from_fn(|i| output(outputs[i])),
        depth_minus_one_to_one: depth_minus_one_to_one != 0,
        ..Default::default()
    }
}

fn info(s: &shader::Shader, hash: u64) -> NvnShaderInfo {
    let mut info = NvnShaderInfo {
        hash,
        cbufs: s.cbufs,
        inputs: s.inputs,
        outputs: s.outputs,
        textures: s.textures.len() as u32,
        storage: s.storage.len() as u32,
        depth: s.depth as u32,
        texture_cbuf: [0; shader::TEXTURES as usize],
        texture_offset: [0; shader::TEXTURES as usize],
        storage_offset: [0; shader::STORAGE as usize],
        cbuf_reach: s.cbuf_reach,
        texture_or: [u32::MAX; shader::TEXTURES as usize],
    };
    for (i, t) in s.textures.iter().enumerate() {
        info.texture_cbuf[i] = if t.cbuf == TEXTURE_CBUF { u32::MAX } else { t.cbuf };
        info.texture_offset[i] = t.handle_offset;
        if let Some((cbuf, offset)) = t.or {
            info.texture_or[i] = cbuf << 16 | offset;
        }
    }
    for (i, &o) in s.storage.iter().enumerate() {
        info.storage_offset[i] = o;
    }
    info
}

/// Translates the program at GPU address `code` with SPH shader type `kind` (1 vertex,
/// 5 fragment). `attribs` (32) and `outputs` (8) are type codes: attributes 0 float, 1 signed,
/// 2 unsigned; outputs 0 float, 1 16-bit unorm, 2 signed, 3 unsigned.
///
/// # Safety
/// `attribs`, `outputs` and `out` point at arrays of those sizes and an `NvnShaderInfo`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_nvn_shader(
    kind: u32,
    code: u64,
    attribs: *const u8,
    outputs: *const u8,
    depth_minus_one_to_one: u32,
    out: *mut NvnShaderInfo,
) {
    let stage = stage(kind, code);
    // SAFETY: forwarded from the caller.
    let opts = unsafe { options(stage, attribs, outputs, depth_minus_one_to_one) };
    let program = read_program(code);
    let s = shader::translate(stage, &program, &opts)
        .unwrap_or_else(|e| fatal(format!("the NVN {stage:?} program at {code:#x}: {e}")));
    // SAFETY: the caller passes an NvnShaderInfo.
    unsafe { out.write(info(&s, shader_hash(&s.spirv))) };
}

#[cfg(not(feature = "host"))]
static CACHE: std::sync::Mutex<Option<crate::shader_cache::Cache>> = std::sync::Mutex::new(None);

/// `switch1_nvn_shader`, plus the stage's compiled binary from the shader cache: `*binary`
/// and `*size` are set to it and 1 returned, or 0 when the cache lacks it (recorded as a
/// miss). Translations and binaries live for the process, so the pointer stays valid.
///
/// # Safety
/// As `switch1_nvn_shader`; `binary` and `size` are writable.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_nvn_program(
    kind: u32,
    code: u64,
    attribs: *const u8,
    outputs: *const u8,
    depth_minus_one_to_one: u32,
    out: *mut NvnShaderInfo,
    binary: *mut *const u8,
    size: *mut usize,
) -> i32 {
    let stage = stage(kind, code);
    // SAFETY: forwarded from the caller.
    let opts = unsafe { options(stage, attribs, outputs, depth_minus_one_to_one) };
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let p = cache.get_or_insert_with(Default::default).program(stage, code, &opts);
    // SAFETY: the caller passes writable pointers.
    unsafe {
        out.write(info(&p.shader, p.hash));
        match &p.binary {
            Some(b) => {
                // The Arc is held by the cache for the process.
                binary.write(b.as_ptr());
                size.write(b.len());
                1
            }
            None => {
                binary.write(std::ptr::null());
                size.write(0);
                0
            }
        }
    }
}

/// `switch1_nvn_program` for the compute program whose code (no program header) is at GPU
/// address `code`, launched with workgroup `block` and `shared` bytes of shared memory.
///
/// # Safety
/// `block` points at 3 entries; `out`, `binary` and `size` are writable.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_nvn_compute(
    code: u64,
    block: *const u32,
    shared: u32,
    out: *mut NvnShaderInfo,
    binary: *mut *const u8,
    size: *mut usize,
) -> i32 {
    // SAFETY: the caller passes 3 entries.
    let block = unsafe { std::slice::from_raw_parts(block, 3) };
    let opts = Options {
        descriptor_set: 0,
        local_size: [block[0], block[1], block[2]],
        shared_size: shared,
        ..Default::default()
    };
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let p = cache.get_or_insert_with(Default::default).program(Stage::Compute, code, &opts);
    // SAFETY: the caller passes writable pointers.
    unsafe {
        out.write(info(&p.shader, p.hash));
        match &p.binary {
            Some(b) => {
                binary.write(b.as_ptr());
                size.write(b.len());
                1
            }
            None => {
                binary.write(std::ptr::null());
                size.write(0);
                0
            }
        }
    }
}

fn shader_hash(spirv: &[u32]) -> u64 {
    shaders::spv_hash(spirv)
}
