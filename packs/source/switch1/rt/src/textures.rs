//! What the host needs to sample a texture: its format, swizzle and memory layout from the
//! texture header ([`Tic`]), and a sampler from the sampler entry ([`Tsc`]).
//!
//! Formats, swizzles and sampler modes follow Eden (`video_core/texture_cache/
//! format_lookup_table.cpp`, `vulkan_common/maxwell_to_vk.cpp`; THIRD_PARTY.md).

use switch1_gpu::texture::{Tic, Tsc};
use vulkan::Gpu;
use vulkan::ash::vk;

/// A texture format on the host: its format, bytes per block and block size in texels.
#[derive(Clone, Copy, Debug)]
pub struct Format {
    pub vk: vk::Format,
    pub bytes: u32,
    pub block: (u32, u32),
    /// Z24S8 depth, which the host holds as 32-bit floats (depth only), converted on upload.
    pub z24s8: bool,
    /// ASTC (LDR) block footprint: the host has no ASTC, so the levels are decoded to RGBA8 on
    /// upload; `bytes` and `block` describe the guest's blocks.
    pub astc: Option<(u32, u32)>,
}

/// The host format of a texture header's format, component types and sRGB flag.
pub fn format(t: &Tic) -> Option<Format> {
    use vk::Format as F;
    const SNORM: u32 = 1;
    const UNORM: u32 = 2;
    const FLOAT: u32 = 7;
    if is_z24s8(t) {
        return Some(Format { vk: F::R32_SFLOAT, bytes: 4, block: (1, 1), z24s8: true, astc: None });
    }
    let same = t.types.iter().all(|&c| c == t.types[0]);
    if !same {
        return None;
    }
    let (c, srgb) = (t.types[0], t.srgb);
    let plain = |vk, bytes| Some(Format { vk, bytes, block: (1, 1), z24s8: false, astc: None });
    let bc = |vk, bytes| Some(Format { vk, bytes, block: (4, 4), z24s8: false, astc: None });
    if let Some((w, h)) = astc_footprint(t.format) {
        if c != UNORM {
            return None;
        }
        let vk = if srgb { F::R8G8B8A8_SRGB } else { F::R8G8B8A8_UNORM };
        return Some(Format { vk, bytes: 16, block: (w, h), z24s8: false, astc: Some((w, h)) });
    }
    match (t.format, c, srgb) {
        (0x08, UNORM, false) => plain(F::A8B8G8R8_UNORM_PACK32, 4),
        (0x08, UNORM, true) => plain(F::A8B8G8R8_SRGB_PACK32, 4),
        (0x08, SNORM, false) => plain(F::A8B8G8R8_SNORM_PACK32, 4),
        (0x09, UNORM, false) => plain(F::A2B10G10R10_UNORM_PACK32, 4),
        (0x1d, UNORM, false) => plain(F::R8_UNORM, 1),
        (0x1d, SNORM, false) => plain(F::R8_SNORM, 1),
        (0x18, UNORM, false) => plain(F::R8G8_UNORM, 2),
        (0x18, SNORM, false) => plain(F::R8G8_SNORM, 2),
        (0x03, FLOAT, false) => plain(F::R16G16B16A16_SFLOAT, 8),
        (0x03, UNORM, false) => plain(F::R16G16B16A16_UNORM, 8),
        (0x03, SNORM, false) => plain(F::R16G16B16A16_SNORM, 8),
        (0x0c, FLOAT, false) => plain(F::R16G16_SFLOAT, 4),
        (0x0c, UNORM, false) => plain(F::R16G16_UNORM, 4),
        (0x0c, SNORM, false) => plain(F::R16G16_SNORM, 4),
        (0x1b, FLOAT, false) => plain(F::R16_SFLOAT, 2),
        (0x1b, UNORM, false) | (0x3a, UNORM, false) => plain(F::R16_UNORM, 2), // 0x3a: Z16, read as its red
        (0x1b, SNORM, false) => plain(F::R16_SNORM, 2),
        (0x21, FLOAT, false) => plain(F::B10G11R11_UFLOAT_PACK32, 4),
        (0x20, FLOAT, false) => plain(F::E5B9G9R9_UFLOAT_PACK32, 4),
        (0x01, FLOAT, false) => plain(F::R32G32B32A32_SFLOAT, 16),
        (0x04, FLOAT, false) => plain(F::R32G32_SFLOAT, 8),
        (0x0f, FLOAT, false) => plain(F::R32_SFLOAT, 4),
        (0x24, UNORM, false) => bc(F::BC1_RGBA_UNORM_BLOCK, 8),
        (0x24, UNORM, true) => bc(F::BC1_RGBA_SRGB_BLOCK, 8),
        (0x25, UNORM, false) => bc(F::BC2_UNORM_BLOCK, 16),
        (0x25, UNORM, true) => bc(F::BC2_SRGB_BLOCK, 16),
        (0x26, UNORM, false) => bc(F::BC3_UNORM_BLOCK, 16),
        (0x26, UNORM, true) => bc(F::BC3_SRGB_BLOCK, 16),
        (0x27, UNORM, false) => bc(F::BC4_UNORM_BLOCK, 8),
        (0x27, SNORM, false) => bc(F::BC4_SNORM_BLOCK, 8),
        (0x28, UNORM, false) => bc(F::BC5_UNORM_BLOCK, 16),
        (0x28, SNORM, false) => bc(F::BC5_SNORM_BLOCK, 16),
        (0x10, FLOAT, false) => bc(F::BC6H_SFLOAT_BLOCK, 16),
        (0x11, FLOAT, false) => bc(F::BC6H_UFLOAT_BLOCK, 16),
        (0x17, UNORM, false) => bc(F::BC7_UNORM_BLOCK, 16),
        (0x17, UNORM, true) => bc(F::BC7_SRGB_BLOCK, 16),
        _ => None,
    }
}

/// The block footprint of an ASTC 2D texture format.
fn astc_footprint(format: u32) -> Option<(u32, u32)> {
    Some(match format {
        0x40 => (4, 4),
        0x41 => (5, 5),
        0x42 => (6, 6),
        0x44 => (8, 8),
        0x45 => (10, 10),
        0x46 => (12, 12),
        0x50 => (5, 4),
        0x51 => (6, 5),
        0x52 => (8, 6),
        0x53 => (10, 8),
        0x54 => (12, 10),
        0x55 => (8, 5),
        0x56 => (10, 5),
        0x57 => (10, 6),
        _ => return None,
    })
}

/// ASTC blocks of a `width` x `height` level to RGBA8 texels. sRGB textures decode the same
/// (the encoded values are kept as they are).
pub fn astc_to_rgba8(blocks: &[u8], width: u32, height: u32, footprint: (u32, u32), out: &mut [u8]) {
    let fp = astc_decode::Footprint::new(footprint.0, footprint.1);
    astc_decode::astc_decode(blocks, width, height, fp, |x, y, c| {
        let at = (y * width + x) as usize * 4;
        out[at..at + 4].copy_from_slice(&c);
    })
    .unwrap_or_else(|e| crate::fatal(format!("ASTC level of {width}x{height}: {e}")));
}

/// The texture header's format is Z24S8 as a depth buffer is sampled: stencil in R (the low
/// byte), depth in G (the high 24 bits).
pub fn is_z24s8(t: &Tic) -> bool {
    t.format == 0x29 && t.types[1] == 2
}

/// Z24S8 texels to their depth as floats, in place.
pub fn z24s8_to_float(texels: &mut [u8]) {
    for t in texels.chunks_exact_mut(4) {
        let v = u32::from_le_bytes(t.try_into().unwrap());
        t.copy_from_slice(&((v >> 8) as f32 / 0xff_ffff as f32).to_le_bytes());
    }
}

/// The view swizzle of a texture header. A depth view has its depth in R, where the guest's
/// Z24S8 has it in G.
pub fn swizzle(t: &Tic, depth: bool) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as S;
    t.swizzle.map(|s| match s {
        0 => S::ZERO,
        2 => S::R,
        3 if depth => S::R,
        3 => S::G,
        4 => S::B,
        5 => S::A,
        6 | 7 => S::ONE,
        _ => S::ZERO,
    })
}

/// The address mode of a WrapMode, with the filter it is used with (Eden's `WrapMode`).
fn address_mode(gpu: &Gpu, wrap: u32, filter: u32) -> Result<vk::SamplerAddressMode, String> {
    use vk::SamplerAddressMode as A;
    Ok(match wrap {
        0 => A::REPEAT,
        1 => A::MIRRORED_REPEAT,
        2 => A::CLAMP_TO_EDGE,
        3 => A::CLAMP_TO_BORDER,
        4 if filter == 2 => A::CLAMP_TO_BORDER,
        4 => A::CLAMP_TO_EDGE,
        5 | 7 if gpu.mirror_clamp_to_edge => A::MIRROR_CLAMP_TO_EDGE,
        _ => return Err(format!("wrap mode {wrap} on {}", gpu.name)),
    })
}

/// A sampler's create info from its entry.
/// The border colour too if it is none of the three Vulkan has built in.
pub fn sampler(gpu: &Gpu, s: &Tsc) -> Result<(vk::SamplerCreateInfo<'static>, Option<[f32; 4]>), String> {
    let filter = |f| match f {
        1 => Ok(vk::Filter::NEAREST),
        2 => Ok(vk::Filter::LINEAR),
        _ => Err(format!("texture filter {f}")),
    };
    if s.reduction != 0 {
        return Err(format!("sampler reduction {}", s.reduction));
    }
    let modes: Vec<_> = s.wrap.iter().map(|&w| address_mode(gpu, w, s.min)).collect::<Result<_, _>>()?;
    let mut custom = None;
    let border = if modes.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER) {
        match s.border {
            [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            b if gpu.custom_border_color => {
                custom = Some(b);
                vk::BorderColor::FLOAT_CUSTOM_EXT
            }
            b => return Err(format!("border color {b:?} on {}", gpu.name)),
        }
    } else {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    };
    // Without mipmapping, the first level only (Eden's `MipmapMode`).
    let (mip, max_lod) = match s.mip {
        1 => (vk::SamplerMipmapMode::NEAREST, 0.25),
        2 => (vk::SamplerMipmapMode::NEAREST, s.max_lod),
        3 => (vk::SamplerMipmapMode::LINEAR, s.max_lod),
        m => return Err(format!("mipmap filter {m}")),
    };
    let min_lod = if s.mip == 1 { 0.0 } else { s.min_lod };
    if std::env::var_os("THESEUS_LIST_SAMPLERS").is_some() {
        eprintln!(
            "[sampler] mip {} lod {}..{} bias {} min {} mag {}",
            s.mip, min_lod, max_lod, s.lod_bias, s.min, s.mag
        );
    }
    let aniso = (1u32 << s.anisotropy) as f32;
    let anisotropic = s.anisotropy > 0 && gpu.features.sampler_anisotropy != 0;
    let compare = [
        vk::CompareOp::NEVER,
        vk::CompareOp::LESS,
        vk::CompareOp::EQUAL,
        vk::CompareOp::LESS_OR_EQUAL,
        vk::CompareOp::GREATER,
        vk::CompareOp::NOT_EQUAL,
        vk::CompareOp::GREATER_OR_EQUAL,
        vk::CompareOp::ALWAYS,
    ];
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(filter(s.mag)?)
        .min_filter(filter(s.min)?)
        .mipmap_mode(mip)
        .address_mode_u(modes[0])
        .address_mode_v(modes[1])
        .address_mode_w(modes[2])
        .mip_lod_bias(s.lod_bias)
        .anisotropy_enable(anisotropic)
        .max_anisotropy(aniso.min(gpu.max_anisotropy))
        .compare_enable(s.compare.is_some())
        .compare_op(compare[s.compare.unwrap_or(0) as usize])
        .min_lod(min_lod)
        .max_lod(max_lod)
        .border_color(border);
    Ok((info, custom))
}

/// Identify a registered view by its pool storage and index. Zero keeps the Maxwell cache
/// rules for unobserved pools and descriptors changed outside the registration API.
pub fn registration(pool: u64, index: u32, sampler: bool, words: &[u32; 8]) -> u64 {
    unsafe extern "C" {
        fn nvn_descriptor(base: u64, index: u32, sampler: i32, words: *const u32) -> u64;
    }
    // Only the accessed slot is required to be mapped. Its translation may have changed.
    let offset = u64::from(index) * 32;
    let address = crate::gpu::translate(pool + offset, 32) as u64;
    // SAFETY: words spans one descriptor and is borrowed only for this call.
    unsafe { nvn_descriptor(address.wrapping_sub(offset), index, sampler.into(), words.as_ptr()) }
}
