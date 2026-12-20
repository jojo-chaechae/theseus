//! Maxwell shader programs and their translation to SPIR-V.
//!
//! A program is a 0x50-byte header (the SPH: stage, inputs and outputs) followed by 64-bit
//! instructions in groups of four: the first word of each 32-byte group holds scheduling
//! controls for the next three. Addresses in a program (branch targets) count bytes from the
//! first word after the header. The translation runs the program as a loop over its basic blocks
//! keyed by address ([`translate`]), so any branch, indirect ones included, has a target.

pub mod spirv;
mod translate;

pub use translate::translate;

macro_rules! ops {
    ($($name:ident = $pat:literal,)*) => {
        /// A Maxwell opcode, named after the instruction and its operand form.
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Op { $($name,)* }
        const TABLE: &[(Op, &str)] = &[$((Op::$name, $pat),)*];
    };
}
include!("opcodes.rs");

/// The opcode of an instruction: the most specific encoding its high 16 bits match.
pub fn decode(insn: u64) -> Option<Op> {
    static SORTED: std::sync::OnceLock<Vec<(u16, u16, Op)>> = std::sync::OnceLock::new();
    let table = SORTED.get_or_init(|| {
        let mut t: Vec<_> = TABLE
            .iter()
            .map(|&(op, pat)| {
                let (mut mask, mut value) = (0u16, 0u16);
                for (i, c) in pat.chars().filter(|&c| c != ' ').enumerate() {
                    if c != '-' {
                        mask |= 1 << (15 - i);
                        value |= ((c == '1') as u16) << (15 - i);
                    }
                }
                (mask, value, op)
            })
            .collect();
        t.sort_by_key(|e| std::cmp::Reverse(e.0.count_ones()));
        t
    });
    let hi = (insn >> 48) as u16;
    table.iter().find(|e| hi & e.0 == e.1).map(|e| e.2)
}

/// The pipeline stage a program runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// How a vertex attribute reaches the vertex shader: the numeric type of its format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttribType {
    #[default]
    Float,
    Sint,
    Uint,
}

/// How a fragment output reaches its render target: the numeric type of its format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutputType {
    #[default]
    Float,
    /// Float output stored to a 16-bit UNORM target (target compilation metadata).
    Unorm16,
    Sint,
    Uint,
}

/// What the translation depends on beyond the program.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Options {
    /// The descriptor set the program's constant buffers and textures are bound in.
    pub descriptor_set: u32,
    /// Vertex attributes' types (vertex programs).
    pub attribs: [AttribType; 32],
    /// Render targets' types, by fragment output (fragment programs).
    pub outputs: [OutputType; 8],
    /// The depth range is -1..1 (the console's OpenGL mode): positions are moved to 0..1.
    pub depth_minus_one_to_one: bool,
    /// Compute programs: the workgroup's size in invocations, and its shared memory in bytes.
    pub local_size: [u32; 3],
    pub shared_size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureKind {
    D1,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// `Texture::cbuf` of a texture whose handle is in the draw's texture constant buffer.
pub const TEXTURE_CBUF: u32 = u32::MAX;

/// A texture a program samples: its handle's byte offset in a constant buffer (the draw's
/// texture constant buffer, or the one `cbuf` names, where a bindless sample's handle came from),
/// and how it is sampled. Bound at binding `CBUFS + index` in the program's set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Texture {
    pub cbuf: u32,
    pub handle_offset: u32,
    /// A second constant buffer word the handle is ORed with (the sampler half of a bindless
    /// handle, as (buffer, byte offset)).
    pub or: Option<(u32, u32)>,
    pub kind: TextureKind,
    pub depth: bool,
}

/// Constant buffers are bound at bindings 0-17 of the program's set (storage buffers of
/// 32-bit words), textures after them, then the storage buffers global memory is read through.
pub const CBUFS: u32 = 18;
/// Texture bindings, from `CBUFS`.
pub const TEXTURES: u32 = 32;
/// Storage buffer bindings, from `CBUFS + TEXTURES`.
pub const STORAGE: u32 = 16;

/// A translated program.
#[derive(Clone, Debug)]
pub struct Shader {
    pub spirv: Vec<u32>,
    /// The constant buffers it reads (bit n: buffer n).
    pub cbufs: u32,
    /// Bytes from the start of each constant buffer it can read; `u32::MAX` when an index
    /// computed at run time (LDC) reaches any of it.
    pub cbuf_reach: [u32; CBUFS as usize],
    pub textures: Vec<Texture>,
    /// Global memory reads go to the storage buffers whose descriptors (address low and high
    /// words, size in bytes) are at these byte offsets of constant buffer 0, as NVN places them.
    /// Buffer `j` is bound at `CBUFS + TEXTURES + j`.
    pub storage: Vec<u32>,
    /// Generic attributes read (bit n: location n).
    pub inputs: u32,
    /// Vertex programs: generic attributes written; fragment programs: render targets written.
    pub outputs: u32,
    /// A compute program that stores to global memory: its storage buffers are writable.
    pub writes: bool,
    /// A fragment program that writes the depth of its fragments.
    pub depth: bool,
}
