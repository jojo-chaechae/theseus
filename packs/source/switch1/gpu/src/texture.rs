//! Texture and sampler descriptors. A texture is named by a handle (bits 0-19 its texture
//! header, 20-31 its sampler; or both the header's index when samplers bind by header). Headers
//! (TIC) and samplers (TSC) are 32-byte entries in pools whose addresses the 3D engine holds.
//!
//! Field layouts follow Eden's `video_core/textures/texture.h` (THIRD_PARTY.md).

use crate::surface;

/// How a texture's texels are laid out in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// A one-dimensional buffer of texels.
    Buffer,
    /// Rows of this many bytes.
    Pitch(u32),
    /// Block linear: blocks of `1 << height` GOBs high and `1 << depth` deep (widths other than
    /// one GOB are not used).
    Block { width: u32, height: u32, depth: u32 },
}

/// TextureType (TIC word 4 bits 23-26).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    D1Buffer,
    D2NoMipmap,
    CubeArray,
}

/// A texture header (TIC entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tic {
    /// TextureFormat (word 0 bits 0-6).
    pub format: u32,
    /// ComponentType of R, G, B, A (1 SNORM, 2 UNORM, 3 SINT, 4 UINT, 5/6 SNORM/UNORM forced to
    /// fp16, 7 FLOAT).
    pub types: [u32; 4],
    /// SwizzleSource of X, Y, Z, W (0 zero, 2-5 R-A, 6 one as integer, 7 one as float).
    pub swizzle: [u32; 4],
    pub address: u64,
    pub layout: Layout,
    pub width: u32,
    pub height: u32,
    /// Depth for 3D textures, layers for arrays.
    pub depth: u32,
    /// Mip levels in memory (max_mip_level + 1).
    pub levels: u32,
    pub kind: Kind,
    pub srgb: bool,
    pub base_layer: u32,
    /// The range of levels sampled (res_min_mip_level, res_max_mip_level).
    pub min_level: u32,
    pub max_level: u32,
    pub normalized: bool,
    pub msaa: u32,
    /// Block-linear rows are padded to `1 << tile_width_spacing` GOBs.
    pub tile_width_spacing: u32,
}

fn bits(w: u32, at: u32, n: u32) -> u32 {
    w >> at & ((1u64 << n) - 1) as u32
}

impl Tic {
    pub fn decode(w: &[u32; 8]) -> Result<Tic, String> {
        let version = bits(w[2], 21, 3);
        let layout = match version {
            0 => Layout::Buffer,
            1 | 2 => Layout::Pitch(bits(w[3], 0, 16) << 5),
            3 | 4 => Layout::Block { width: bits(w[3], 0, 3), height: bits(w[3], 3, 3), depth: bits(w[3], 6, 3) },
            v => return Err(format!("texture header version {v}")),
        };
        let kind = match bits(w[4], 23, 4) {
            0 => Kind::D1,
            1 => Kind::D2,
            2 => Kind::D3,
            3 => Kind::Cube,
            4 => Kind::D1Array,
            5 => Kind::D2Array,
            6 => Kind::D1Buffer,
            7 => Kind::D2NoMipmap,
            8 => Kind::CubeArray,
            k => return Err(format!("texture type {k}")),
        };
        let width = if layout == Layout::Buffer {
            (bits(w[3], 0, 16) << 16 | bits(w[4], 0, 16)) + 1
        } else {
            bits(w[4], 0, 16) + 1
        };
        Ok(Tic {
            format: bits(w[0], 0, 7),
            types: [bits(w[0], 7, 3), bits(w[0], 10, 3), bits(w[0], 13, 3), bits(w[0], 16, 3)],
            swizzle: [bits(w[0], 19, 3), bits(w[0], 22, 3), bits(w[0], 25, 3), bits(w[0], 28, 3)],
            address: (bits(w[2], 0, 16) as u64) << 32 | w[1] as u64,
            layout,
            width,
            height: bits(w[5], 0, 16) + 1,
            depth: bits(w[5], 16, 14) + 1,
            levels: if layout == Layout::Buffer { 1 } else { bits(w[3], 28, 4) + 1 },
            kind,
            srgb: bits(w[4], 22, 1) != 0,
            base_layer: bits(w[4], 16, 3) | bits(w[2], 16, 5) << 3 | bits(w[2], 29, 3) << 8,
            min_level: bits(w[7], 0, 4),
            max_level: bits(w[7], 4, 4),
            normalized: bits(w[5], 31, 1) != 0,
            msaa: bits(w[7], 8, 4),
            tile_width_spacing: if matches!(layout, Layout::Block { .. }) { bits(w[3], 10, 3) } else { 0 },
        })
    }
}

/// A sampler (TSC entry).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tsc {
    /// WrapMode of U, V, P (0 wrap, 1 mirror, 2 clamp to edge, 3 border, 4 clamp (OpenGL), 5
    /// mirror once clamp to edge, 6 mirror once border, 7 mirror once clamp (OpenGL)).
    pub wrap: [u32; 3],
    /// The depth comparison (DepthCompareFunc: 0 never ... 7 always), if enabled.
    pub compare: Option<u32>,
    pub srgb: bool,
    /// Log2 of the maximum anisotropy.
    pub anisotropy: u32,
    /// TextureFilter (1 nearest, 2 linear).
    pub mag: u32,
    pub min: u32,
    /// TextureMipmapFilter (1 none, 2 nearest, 3 linear).
    pub mip: u32,
    /// SamplerReduction (0 weighted average, 1 min, 2 max).
    pub reduction: u32,
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: [f32; 4],
}

impl Tsc {
    pub fn decode(w: &[u32; 8]) -> Tsc {
        let bias = bits(w[1], 12, 13);
        Tsc {
            wrap: [bits(w[0], 0, 3), bits(w[0], 3, 3), bits(w[0], 6, 3)],
            compare: (bits(w[0], 9, 1) != 0).then(|| bits(w[0], 10, 3)),
            srgb: bits(w[0], 13, 1) != 0,
            anisotropy: bits(w[0], 20, 3),
            mag: bits(w[1], 0, 2),
            min: bits(w[1], 4, 2),
            mip: bits(w[1], 6, 2),
            reduction: bits(w[1], 10, 2),
            // 13-bit signed, 8 fraction bits.
            lod_bias: (((bias << 19) as i32) >> 19) as f32 / 256.0,
            min_lod: bits(w[2], 0, 12) as f32 / 256.0,
            max_lod: bits(w[2], 12, 12) as f32 / 256.0,
            border: [f32::from_bits(w[4]), f32::from_bits(w[5]), f32::from_bits(w[6]), f32::from_bits(w[7])],
        }
    }
}

/// Where one level of one layer is in a texture's memory, and its shape: the byte offset, bytes
/// per row of blocks, rows of blocks, the block height (log2 GOBs) it is laid out with, and its
/// size in texels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub offset: usize,
    pub row_bytes: usize,
    pub rows: usize,
    pub block_height: u32,
    pub width: u32,
    pub height: u32,
    /// Slices of a 3D texture's level (1 otherwise) and the block depth (log2 slices) they are laid out with.
    pub depth: u32,
    pub block_depth: u32,
}

/// The block height a level of `rows` block rows is laid out with: the texture's, made smaller
/// while half of it would still cover the level (`AdjustTileSize`).
fn level_block_height(block_height: u32, rows: usize) -> u32 {
    let mut b = block_height;
    while b > 0 && rows <= 8 << (b - 1) {
        b -= 1;
    }
    b
}

/// The levels of every layer of a 2D texture of `bytes` per block of `block` texels in memory
/// (layer by layer, then level by level), and the bytes it covers. Levels and layers are laid
/// out as Eden's `video_core/texture_cache/util.cpp` has it. Only one GOB wide blocks, no tile width spacing.
pub fn levels(t: &Tic, bytes: u32, block: (u32, u32), layers: u32) -> Result<(Vec<Level>, usize), String> {
    let mut out = vec![];
    let shape = |l: u32| {
        let (w, h) = ((t.width >> l).max(1), (t.height >> l).max(1));
        (w, h, w.div_ceil(block.0) as usize * bytes as usize, h.div_ceil(block.1) as usize)
    };
    match t.layout {
        Layout::Pitch(pitch) => {
            if t.levels != 1 || layers != 1 {
                return Err(format!("a pitch texture of {} levels and {layers} layers", t.levels));
            }
            let (width, height, row_bytes, rows) = shape(0);
            out.push(Level {
                offset: 0,
                row_bytes,
                rows,
                block_height: u32::MAX,
                width,
                height,
                depth: 1,
                block_depth: 0,
            });
            let size = pitch as usize * (rows - 1) + row_bytes;
            Ok((out, size))
        }
        Layout::Block { width: 0, height: bh, depth: bd }
            if t.kind == Kind::D3 && t.tile_width_spacing == 0 && layers == 1 =>
        {
            let mut at = 0;
            for l in 0..t.levels {
                let (width, height, row_bytes, rows) = shape(l);
                let depth = (t.depth >> l).max(1);
                let (b, mut d) = if t.levels == 1 { (bh, bd) } else { (level_block_height(bh, rows), bd) };
                while t.levels > 1 && d > 0 && depth as usize <= 1 << (d - 1) {
                    d -= 1;
                }
                out.push(Level { offset: at, row_bytes, rows, block_height: b, width, height, depth, block_depth: d });
                at += surface::block_linear_size_3d(row_bytes, rows, depth as usize, b, d);
            }
            Ok((out, at))
        }
        Layout::Block { width: 0, height: bh, depth: 0 } if t.tile_width_spacing == 0 => {
            let mut layer = 0;
            for l in 0..t.levels {
                let (width, height, row_bytes, rows) = shape(l);
                let b = if t.levels == 1 { bh } else { level_block_height(bh, rows) };
                out.push(Level {
                    offset: layer,
                    row_bytes,
                    rows,
                    block_height: b,
                    width,
                    height,
                    depth: 1,
                    block_depth: 0,
                });
                layer += surface::block_linear_size(row_bytes, rows, b);
            }
            // Layers are aligned to the block size of the texture's first level (`AlignLayerSize`).
            let align = 512 << level_block_height(bh, t.height.next_multiple_of(block.1) as usize);
            let stride = if layers > 1 { layer.next_multiple_of(align) } else { layer };
            let first = out.clone();
            for n in 1..layers as usize {
                out.extend(first.iter().map(|l| Level { offset: l.offset + n * stride, ..*l }));
            }
            Ok((out, stride * (layers as usize - 1) + layer))
        }
        l => Err(format!("texture layout {l:?}, tile width spacing {}", t.tile_width_spacing)),
    }
}

/// Copies one level out of guest memory `mem` (from the texture's start) into rows of blocks.
pub fn read_level(t: &Tic, l: &Level, mem: &[u8], out: &mut [u8]) {
    match t.layout {
        Layout::Pitch(p) => {
            for (y, r) in out.chunks_mut(l.row_bytes).enumerate() {
                r.copy_from_slice(&mem[l.offset + y * p as usize..][..l.row_bytes]);
            }
        }
        _ if t.kind == Kind::D3 => surface::deswizzle_3d(
            &mem[l.offset..],
            l.row_bytes,
            l.rows,
            l.depth as usize,
            l.block_height,
            l.block_depth,
            out,
        ),
        _ => surface::deswizzle(&mem[l.offset..], l.row_bytes, l.rows, l.block_height, out),
    }
}

/// A cheap hash of guest memory, to see whether a texture changed. Sixty-four independent 32-bit
/// lanes over each 256 bytes, so the compiler vectorizes it and it runs at memory speed; a
/// scalar four-lane version took a third of the render thread.
pub fn hash(mem: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was checked.
        return unsafe { hash_avx2(mem) };
    }
    hash_lanes(mem)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn hash_avx2(mem: &[u8]) -> u64 {
    hash_lanes(mem)
}

#[inline(always)]
fn hash_lanes(mem: &[u8]) -> u64 {
    const K: u32 = 0x9e37_79b1;
    const K64: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = [0u32; 64];
    for (i, h) in h.iter_mut().enumerate() {
        *h = (i as u32 + 1).wrapping_mul(K);
    }
    let (blocks, rest) = mem.as_chunks::<256>();
    for b in blocks {
        for (l, h) in h.iter_mut().enumerate() {
            let w = u32::from_le_bytes(b[l * 4..l * 4 + 4].try_into().unwrap());
            let x = (*h ^ w).wrapping_mul(K);
            *h = x ^ x >> 15;
        }
    }
    let mut r = mem.len() as u64;
    for h in h {
        r = (r.rotate_left(5) ^ h as u64).wrapping_mul(K64);
    }
    for &b in rest {
        r = (r.rotate_left(5) ^ b as u64).wrapping_mul(K64);
    }
    r
}

/// A handle's texture header and sampler indices.
pub fn handle(raw: u32, via_header: bool) -> (u32, u32) {
    if via_header { (raw, raw) } else { (raw & 0xf_ffff, raw >> 20) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_sees_every_byte() {
        let mut m = vec![0u8; 1000];
        let base = hash(&m);
        for i in 0..m.len() {
            m[i] ^= 1;
            assert_ne!(hash(&m), base, "byte {i}");
            m[i] ^= 1;
        }
        assert_eq!(hash(&m), base);
        m.swap(0, 4); // equal bytes: no change
        m[0] = 1;
        m[260] = 2;
        let a = hash(&m);
        m.swap(0, 260); // same bytes in other places
        assert_ne!(hash(&m), a);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(unsafe { hash_avx2(&m) }, hash_lanes(&m));
        }
    }

    #[test]
    fn decodes_a_block_linear_2d_header() {
        // A8B8G8R8 UNORM, swizzle R G B A, at 0x5_1234_5600, block height 16 GOBs, 256x128, 9
        // levels, 2D.
        let mut w = [0u32; 8];
        w[0] = 0x08 | 2 << 7 | 2 << 10 | 2 << 13 | 2 << 16 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28;
        w[1] = 0x1234_5600;
        w[2] = 5 | 3 << 21;
        w[3] = 4 << 3 | 8 << 28;
        w[4] = 255 | 1 << 23;
        w[5] = 127 | 1 << 31;
        let t = Tic::decode(&w).unwrap();
        assert_eq!(t.format, 8);
        assert_eq!(t.types, [2; 4]);
        assert_eq!(t.swizzle, [2, 3, 4, 5]);
        assert_eq!(t.address, 0x5_1234_5600);
        assert_eq!(t.layout, Layout::Block { width: 0, height: 4, depth: 0 });
        assert_eq!((t.width, t.height, t.depth, t.levels), (256, 128, 1, 9));
        assert_eq!(t.kind, Kind::D2);
        assert!(t.normalized);
    }

    #[test]
    fn decodes_a_sampler() {
        let mut w = [0u32; 8];
        w[0] = 2 | 2 << 3 | 1 << 9 | 3 << 10;
        w[1] = 2 | 2 << 4 | 3 << 6 | (0x1fff - 0x7f) << 12;
        w[2] = 0x80 | 0xd00 << 12;
        w[7] = 1.0f32.to_bits();
        let s = Tsc::decode(&w);
        assert_eq!(s.wrap, [2, 2, 0]);
        assert_eq!(s.compare, Some(3));
        assert_eq!((s.mag, s.min, s.mip), (2, 2, 3));
        assert_eq!(s.lod_bias, -128.0 / 256.0);
        assert_eq!((s.min_lod, s.max_lod), (0.5, 13.0));
        assert_eq!(s.border, [0.0, 0.0, 0.0, 1.0]);
    }

    fn tic(width: u32, height: u32, levels: u32, bh: u32) -> Tic {
        let mut w = [0u32; 8];
        w[0] = 0x08 | 2 << 7 | 2 << 10 | 2 << 13 | 2 << 16;
        w[2] = 3 << 21;
        w[3] = bh << 3 | (levels - 1) << 28;
        w[4] = (width - 1) | 1 << 23;
        w[5] = height - 1;
        Tic::decode(&w).unwrap()
    }

    #[test]
    fn levels_shrink_their_block_height() {
        let t = tic(256, 256, 3, 4);
        let (l, size) = levels(&t, 4, (1, 1), 1).unwrap();
        // 1024 bytes x 256 rows at 16 GOBs high; 512 x 128 at 16; 256 x 64 at 8.
        assert_eq!(
            l.iter().map(|l| (l.offset, l.block_height)).collect::<Vec<_>>(),
            [(0, 4), (262144, 4), (262144 + 65536, 3)]
        );
        assert_eq!(size, 262144 + 65536 + 16384);
    }

    #[test]
    fn bc_levels_count_blocks() {
        let mut t = tic(64, 64, 1, 1);
        t.format = 0x24;
        let (l, _) = levels(&t, 8, (4, 4), 1).unwrap();
        assert_eq!((l[0].row_bytes, l[0].rows), (128, 16));
    }
}
