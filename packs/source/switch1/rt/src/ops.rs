//! What the command processor hands the renderer, without the host GPU: surfaces as the
//! engines' registers describe them, clears, draws and compute launches, and what completes when
//! the work before it is done.

use ash::vk;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use switch1_gpu::shader;

/// How a surface's bytes are laid out in guest memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    /// Rows of this many bytes.
    Pitch(u32),
    /// Block linear with blocks of `1 << n` GOBs.
    Block(u32),
}

/// A render target or depth buffer as the 3D engine's registers describe it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Surface {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    /// A RenderTargetFormat, or a DepthFormat for depth.
    pub format: u32,
    pub depth: bool,
    pub layout: Layout,
}

/// What kind of values a color format holds (how clear values are given).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Float,
    Uint,
    Sint,
}

/// A RenderTargetFormat's host format, bytes per pixel and kind.
pub fn color_format(f: u32) -> Option<(vk::Format, u32, Kind)> {
    use Kind::*;
    use vk::Format as F;
    Some(match f {
        0xc0 | 0xc3 => (F::R32G32B32A32_SFLOAT, 16, Float),
        0xc1 | 0xc4 => (F::R32G32B32A32_SINT, 16, Sint),
        0xc2 | 0xc5 => (F::R32G32B32A32_UINT, 16, Uint),
        0xc6 => (F::R16G16B16A16_UNORM, 8, Float),
        0xc7 => (F::R16G16B16A16_SNORM, 8, Float),
        0xc8 => (F::R16G16B16A16_SINT, 8, Sint),
        0xc9 => (F::R16G16B16A16_UINT, 8, Uint),
        0xca | 0xce => (F::R16G16B16A16_SFLOAT, 8, Float),
        0xcb => (F::R32G32_SFLOAT, 8, Float),
        0xcc => (F::R32G32_SINT, 8, Sint),
        0xcd => (F::R32G32_UINT, 8, Uint),
        0xcf | 0xe6 => (F::B8G8R8A8_UNORM, 4, Float),
        0xd0 | 0xe7 => (F::B8G8R8A8_SRGB, 4, Float),
        0xd1 => (F::A2B10G10R10_UNORM_PACK32, 4, Float),
        0xd2 => (F::A2B10G10R10_UINT_PACK32, 4, Uint),
        0xd5 | 0xf9 => (F::R8G8B8A8_UNORM, 4, Float),
        0xd6 | 0xfa => (F::R8G8B8A8_SRGB, 4, Float),
        0xd7 => (F::R8G8B8A8_SNORM, 4, Float),
        0xd8 => (F::R8G8B8A8_SINT, 4, Sint),
        0xd9 => (F::R8G8B8A8_UINT, 4, Uint),
        0xda => (F::R16G16_UNORM, 4, Float),
        0xdb => (F::R16G16_SNORM, 4, Float),
        0xdc => (F::R16G16_SINT, 4, Sint),
        0xdd => (F::R16G16_UINT, 4, Uint),
        0xde => (F::R16G16_SFLOAT, 4, Float),
        0xdf => (F::A2R10G10B10_UNORM_PACK32, 4, Float),
        0xe0 => (F::B10G11R11_UFLOAT_PACK32, 4, Float),
        0xe3 => (F::R32_SINT, 4, Sint),
        0xe4 => (F::R32_UINT, 4, Uint),
        0xe5 => (F::R32_SFLOAT, 4, Float),
        0xe8 => (F::R5G6B5_UNORM_PACK16, 2, Float),
        0xea => (F::R8G8_UNORM, 2, Float),
        0xeb => (F::R8G8_SNORM, 2, Float),
        0xec => (F::R8G8_SINT, 2, Sint),
        0xed => (F::R8G8_UINT, 2, Uint),
        0xee => (F::R16_UNORM, 2, Float),
        0xef => (F::R16_SNORM, 2, Float),
        0xf0 => (F::R16_SINT, 2, Sint),
        0xf1 => (F::R16_UINT, 2, Uint),
        0xf2 => (F::R16_SFLOAT, 2, Float),
        0xf3 => (F::R8_UNORM, 1, Float),
        0xf4 => (F::R8_SNORM, 1, Float),
        0xf5 => (F::R8_SINT, 1, Sint),
        0xf6 => (F::R8_UINT, 1, Uint),
        _ => return None,
    })
}

/// What the guest sees of the GPU's progress: a semaphore or report written, a syncpoint
/// increment reached.
pub enum Done {
    /// Host address, value.
    Word(usize, u32),
    /// A four-word semaphore or report at the host address: value, then the timestamp.
    Long(usize, u64),
    Syncpt(u32, u32),
}

impl Done {
    pub fn run(self) {
        match self {
            // SAFETY: mapped, aligned guest memory (translated when the work was submitted).
            Done::Word(at, v) => unsafe { (*(at as *const AtomicU32)).store(v, Ordering::Release) },
            Done::Long(at, v) => {
                let p = at as *const AtomicU64;
                // SAFETY: as above, sixteen bytes.
                unsafe {
                    (*p.add(1)).store(crate::gpu::gpu_ticks(), Ordering::Relaxed);
                    (*p).store(v, Ordering::Release);
                }
            }
            // SAFETY: plain values.
            Done::Syncpt(id, inc) => unsafe { nvdrv_syncpt_reach(id, inc) },
        }
    }
}

unsafe extern "C" {
    fn nvdrv_syncpt_reach(id: u32, inc: u32);
}

/// A draw as the 3D engine's registers describe it.
pub struct Draw<'a> {
    /// The 3D engine's registers.
    pub regs: &'a [u32],
    /// The color attachments, by fragment output.
    pub colors: &'a [Option<Surface>],
    pub depth: Option<Surface>,
    /// The programs' addresses.
    pub vertex: u64,
    pub fragment: Option<u64>,
    /// The vertex and the fragment stage's constant buffers: address and size by slot.
    pub cbufs: [[(u64, u32); shader::CBUFS as usize]; 2],
    pub indexed: bool,
    pub instances: u32,
    pub trace: bool,
    /// The groups of 16 registers written since the stream's last draw, one bit each.
    pub changed: [u64; 4],
}

/// The register groups (16 registers each, as in [`Draw::changed`]) of inclusive ranges.
pub const fn reg_groups(ranges: &[(usize, usize)]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut i = 0;
    while i < ranges.len() {
        let mut g = ranges[i].0 >> 4;
        while g <= ranges[i].1 >> 4 {
            out[g >> 6] |= 1 << (g & 63);
            g += 1;
        }
        i += 1;
    }
    out
}

impl Draw<'_> {
    /// Whether a register of `groups` (from [`reg_groups`]) was written since the last draw.
    pub fn touched(&self, groups: &[u64; 4]) -> bool {
        self.changed.iter().zip(groups).any(|(c, g)| c & g != 0)
    }

    /// The vertex program's attribute types, from the vertex attribute formats.
    pub fn attribs(&self) -> [shader::AttribType; 32] {
        std::array::from_fn(|i| match self.regs[0x458 + i] >> 27 & 7 {
            3 => shader::AttribType::Sint,
            4 => shader::AttribType::Uint,
            _ => shader::AttribType::Float,
        })
    }

    /// The vertex program's options, with its constant buffers and textures in `set` and the
    /// attribute types `attribs` ([`Self::attribs`]).
    pub fn vertex_options_with(&self, set: u32, attribs: [shader::AttribType; 32]) -> shader::Options {
        let depth_minus_one_to_one = self.regs[0x35f] == 0;
        shader::Options { descriptor_set: set, attribs, depth_minus_one_to_one, ..Default::default() }
    }

    /// The fragment program's options, with each attached render target's numeric kind and its
    /// constant buffers and textures in `set`. Missing attachments default to float.
    pub fn fragment_options(&self, set: u32) -> shader::Options {
        let mut outputs = [shader::OutputType::Float; 8];
        for (rt, color) in self.colors.iter().enumerate().take(outputs.len()) {
            if let Some(surface) = color {
                let (_, _, kind) = color_format(surface.format)
                    .unwrap_or_else(|| fatal(format!("color format {:#x} is not implemented", surface.format)));
                outputs[rt] = match kind {
                    Kind::Float if matches!(surface.format, 0xee | 0xda | 0xc6) => shader::OutputType::Unorm16,
                    Kind::Float => shader::OutputType::Float,
                    Kind::Sint => shader::OutputType::Sint,
                    Kind::Uint => shader::OutputType::Uint,
                };
            }
        }
        shader::Options { descriptor_set: set, outputs, ..Default::default() }
    }
}

/// A compute launch as the compute engine's registers and the launch descriptor describe it.
pub struct Dispatch<'a> {
    /// The compute engine's registers.
    pub regs: &'a [u32],
    /// The program's address.
    pub program: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Shared memory in bytes.
    pub shared: u32,
    /// The constant buffers: address and size by slot.
    pub cbufs: [(u64, u32); shader::CBUFS as usize],
    /// A texture handle's sampler index is its header index.
    pub linked: bool,
    pub trace: bool,
}

/// A clear of one color target: its values as given (floats' bits, or integers) and the
/// rectangle, x, y, width, height.
pub struct ColorClear {
    pub target: Surface,
    pub values: [u32; 4],
    pub rect: [u32; 4],
}

pub struct DepthClear {
    pub target: Surface,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
    pub rect: [u32; 4],
}

/// `N` words of guest memory at GPU address `va`.
pub(crate) fn read_words<const N: usize>(va: u64) -> [u32; N] {
    let host = crate::gpu::translate(va, 4 * N as u64);
    // SAFETY: mapped guest memory; words may be unaligned.
    unsafe { std::ptr::read_unaligned(host as *const [u32; N]) }
}

use crate::gpu::fatal;
use switch1_gpu::surface;
/// A DepthFormat's host formats (the first the device can render to is used), bytes per pixel
/// and aspects.
pub(crate) fn depth_format(f: u32) -> Option<(&'static [vk::Format], u32, vk::ImageAspectFlags)> {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    const D24S8: &[F] = &[F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT];
    Some(match f {
        0x0a => (&[F::D32_SFLOAT], 4, A::DEPTH),
        0x13 => (&[F::D16_UNORM], 2, A::DEPTH),
        0x14 | 0x16 => (D24S8, 4, A::DEPTH | A::STENCIL),
        0x15 => (&[F::X8_D24_UNORM_PACK32, F::D32_SFLOAT], 4, A::DEPTH),
        0x17 => (&[F::S8_UINT, F::D32_SFLOAT_S8_UINT], 1, A::STENCIL),
        0x19 => (&[F::D32_SFLOAT_S8_UINT], 8, A::DEPTH | A::STENCIL),
        _ => return None,
    })
}

impl Surface {
    /// Bytes per pixel.
    pub(crate) fn bpp(&self) -> u32 {
        let b =
            if self.depth { depth_format(self.format).map(|f| f.1) } else { color_format(self.format).map(|f| f.1) };
        b.unwrap_or_else(|| {
            fatal(format!(
                "{} format {:#x} is not implemented",
                if self.depth { "depth" } else { "color" },
                self.format
            ))
        })
    }

    /// The guest memory the surface covers.
    pub(crate) fn size(&self) -> usize {
        let (row, h) = (self.width as usize * self.bpp() as usize, self.height as usize);
        match self.layout {
            Layout::Pitch(p) => p as usize * (h - 1) + row,
            Layout::Block(bh) => surface::block_linear_size(row, h, bh),
        }
    }

    /// Copies rows of pixels out of guest memory `mem`.
    pub(crate) fn read(&self, mem: &[u8], rows: &mut [u8]) {
        let row = self.width as usize * self.bpp() as usize;
        match self.layout {
            Layout::Pitch(p) => {
                for (y, r) in rows.chunks_mut(row).enumerate() {
                    r.copy_from_slice(&mem[y * p as usize..][..row]);
                }
            }
            Layout::Block(bh) => surface::deswizzle(mem, row, self.height as usize, bh, rows),
        }
    }

    /// Copies rows of pixels into guest memory `mem`.
    pub(crate) fn write(&self, rows: &[u8], mem: &mut [u8]) {
        let row = self.width as usize * self.bpp() as usize;
        match self.layout {
            Layout::Pitch(p) => {
                for (y, r) in rows.chunks(row).enumerate() {
                    mem[y * p as usize..][..row].copy_from_slice(r);
                }
            }
            Layout::Block(bh) => surface::swizzle(rows, row, self.height as usize, bh, mem),
        }
    }
}
