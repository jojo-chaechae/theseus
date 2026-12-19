//! Textures an NVN replace backend samples (runtime/nvn_gnm.c): texture headers decoded and
//! their first level read out of guest memory as the renderer reads it (render.rs `upload`).
use switch1_gpu::texture::{self as tex, Layout, Tic};

use crate::gpu::translate;
use crate::textures;

/// A texture header's first level as rows of host blocks.
#[repr(C)]
pub struct NvnTexture {
    /// GPU address and the bytes of guest memory the first level covers.
    pub address: u64,
    pub guest_size: u64,
    /// The host format (a `VkFormat`); ASTC is decoded to R8G8B8A8, Z24S8 to R32 float.
    pub vk_format: u32,
    pub width: u32,
    pub height: u32,
    /// Bytes per block and the block size in texels, after decoding.
    pub bytes: u32,
    pub block_width: u32,
    pub block_height: u32,
    /// SwizzleSource of X, Y, Z, W (0 zero, 2-5 R-A, 6 and 7 one).
    pub swizzle: [u32; 4],
    /// The layer count (1 for a single layer).
    pub layers: u32,
    /// The first level sampled (res_min_mip_level).
    pub min_level: u32,
    /// Slices of a 3D texture's first level, read one after another; 1 for 2D.
    pub depth: u32,
    /// 1 for a cube map (`layers` counts faces, 6 per cube), else 0.
    pub cube: u32,
}

fn decode(words: *const u32) -> Option<(Tic, textures::Format, tex::Level, usize)> {
    // SAFETY: the caller passes the 8 words of a texture header.
    let w: [u32; 8] = unsafe { std::ptr::read_unaligned(words as *const [u32; 8]) };
    let t = Tic::decode(&w).ok()?;
    if t.layout == Layout::Buffer || !t.normalized || t.msaa != 0 {
        return None;
    }
    let f = textures::format(&t)?;
    if t.kind == tex::Kind::D3 && f.astc.is_some() {
        return None;
    }
    // The first level of the first layer.
    let (list, _) = tex::levels(&t, f.bytes, f.block, 1).ok()?;
    let l = *list.first()?;
    let size = match t.layout {
        Layout::Pitch(p) => p as usize * (l.rows - 1) + l.row_bytes,
        _ if t.kind == tex::Kind::D3 => switch1_gpu::surface::block_linear_size_3d(
            l.row_bytes,
            l.rows,
            l.depth as usize,
            l.block_height,
            l.block_depth,
        ),
        _ => switch1_gpu::surface::block_linear_size(l.row_bytes, l.rows, l.block_height),
    };
    Some((t, f, l, size))
}

/// Decodes the texture header `words` (8). 1 and `*out` set, or 0 for a header the backend
/// cannot sample yet (buffers, multisamples, unnormalized coordinates, unknown formats).
///
/// # Safety
/// `words` points at 8 words; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_nvn_texture(words: *const u32, out: *mut NvnTexture) -> i32 {
    let Some((t, f, l, size)) = decode(words) else { return 0 };
    let (bytes, block) = if f.astc.is_some() { (4, (1, 1)) } else { (f.bytes, f.block) };
    let n = NvnTexture {
        address: t.address,
        guest_size: size as u64,
        vk_format: f.vk.as_raw() as u32,
        width: l.width,
        height: l.height,
        bytes,
        block_width: block.0,
        block_height: block.1,
        swizzle: t.swizzle,
        layers: match t.kind {
            tex::Kind::Cube | tex::Kind::CubeArray => 6 * t.depth.max(1),
            tex::Kind::D3 => 1,
            _ => t.depth.max(1),
        },
        min_level: t.min_level,
        depth: l.depth.max(1),
        cube: matches!(t.kind, tex::Kind::Cube | tex::Kind::CubeArray) as u32,
    };
    // SAFETY: the caller passes a writable NvnTexture.
    unsafe { out.write(n) };
    1
}

/// Reads the first level of the texture header `words` into `dst`, rows of blocks `pitch`
/// bytes apart (`rows` of them at most). 1, or 0 as `switch1_nvn_texture`.
///
/// # Safety
/// `words` points at 8 words; `dst` holds `pitch * rows` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_nvn_texture_read(words: *const u32, dst: *mut u8, pitch: u32, rows: u32) -> i32 {
    let Some((t, f, l, size)) = decode(words) else { return 0 };
    // SAFETY: nvdrv maps the range or stops the program.
    let mem = unsafe { std::slice::from_raw_parts(translate(t.address, size as u64), size) };
    let (row_bytes, nrows) = if f.astc.is_some() {
        (l.width as usize * 4, l.height as usize * l.depth.max(1) as usize)
    } else {
        (l.row_bytes, l.rows * l.depth.max(1) as usize)
    };
    if row_bytes > pitch as usize || nrows > rows as usize {
        return 0;
    }
    let mut packed = vec![0u8; row_bytes * nrows];
    if let Some(fp) = f.astc {
        let mut blocks = vec![0; l.row_bytes * l.rows];
        tex::read_level(&t, &l, mem, &mut blocks);
        textures::astc_to_rgba8(&blocks, l.width, l.height, fp, &mut packed);
    } else {
        tex::read_level(&t, &l, mem, &mut packed);
    }
    if f.z24s8 {
        textures::z24s8_to_float(&mut packed);
    }
    // SAFETY: the caller passes `pitch * rows` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst, pitch as usize * rows as usize) };
    for (y, r) in packed.chunks(row_bytes).enumerate() {
        out[y * pitch as usize..][..row_bytes].copy_from_slice(r);
    }
    1
}
