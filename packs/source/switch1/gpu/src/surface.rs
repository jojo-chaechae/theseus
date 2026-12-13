//! Surfaces as the console's GPU lays them out in memory.
//!
//! A block-linear surface is made of GOBs, 64 bytes by 8 rows (512 bytes). A block is one GOB wide
//! and `1 << block_height_log2` GOBs tall, its GOBs stored top to bottom; blocks are stored row by
//! row, `ceil(row bytes / 64)` to a row. Inside a GOB, bytes are swizzled in 16-byte pieces
//! ([`gob_offset`]).

/// The offset of byte `x` of row `y` inside a GOB.
pub fn gob_offset(x: usize, y: usize) -> usize {
    ((x % 64) / 32) * 256 + ((y % 8) / 2) * 64 + ((x % 32) / 16) * 32 + (y % 2) * 16 + (x % 16)
}

/// The bytes a block-linear surface of `row_bytes` by `height` covers.
pub fn block_linear_size(row_bytes: usize, height: usize, block_height_log2: u32) -> usize {
    let block_rows = 8 << block_height_log2;
    row_bytes.div_ceil(64) * height.div_ceil(block_rows) * (512 << block_height_log2)
}

/// The size of a block-linear volume of `depth` slices of `height` rows, in blocks `1 << block_height_log2`
/// GOBs high and `1 << block_depth_log2` slices deep.
pub fn block_linear_size_3d(
    row_bytes: usize,
    height: usize,
    depth: usize,
    block_height_log2: u32,
    block_depth_log2: u32,
) -> usize {
    let block_rows = 8 << block_height_log2;
    row_bytes.div_ceil(64)
        * height.div_ceil(block_rows)
        * depth.div_ceil(1 << block_depth_log2)
        * (512 << (block_height_log2 + block_depth_log2))
}

/// Copies a block-linear volume into slices of rows of `row_bytes`, one after another.
pub fn deswizzle_3d(
    src: &[u8],
    row_bytes: usize,
    height: usize,
    depth: usize,
    block_height_log2: u32,
    block_depth_log2: u32,
    out: &mut [u8],
) {
    let gobs_per_row = row_bytes.div_ceil(64);
    let block_rows = 8 << block_height_log2;
    let block_bytes = 512 << (block_height_log2 + block_depth_log2);
    let blocks_y = height.div_ceil(block_rows);
    for z in 0..depth {
        let slice = (z >> block_depth_log2) * blocks_y * gobs_per_row * block_bytes;
        let in_block = ((z & ((1 << block_depth_log2) - 1)) << block_height_log2) * 512;
        for y in 0..height {
            let row = slice + (y / block_rows) * gobs_per_row * block_bytes + in_block + ((y % block_rows) / 8) * 512;
            let at = (z * height + y) * row_bytes;
            let dst = &mut out[at..at + row_bytes];
            for x in (0..row_bytes).step_by(16) {
                let o = row + (x / 64) * block_bytes + gob_offset(x, y);
                let n = 16.min(row_bytes - x);
                dst[x..x + n].copy_from_slice(&src[o..o + n]);
            }
        }
    }
}

/// Copies a block-linear surface into rows of `row_bytes`, one after another.
///
/// The surface is read in order, a GOB at a time: reading along a row instead, a piece from each
/// block of the row, took the PS4's CPU 18 ms for a 1080p frame.
pub fn deswizzle(src: &[u8], row_bytes: usize, height: usize, block_height_log2: u32, out: &mut [u8]) {
    let gobs_per_row = row_bytes.div_ceil(64);
    let block_bytes = 512 << block_height_log2;
    let gob_rows = height.div_ceil(8);
    for gy in 0..gob_rows {
        let row_base =
            (gy >> block_height_log2) * gobs_per_row * block_bytes + (gy & ((1 << block_height_log2) - 1)) * 512;
        let rows = 8.min(height - gy * 8);
        for gx in 0..gobs_per_row {
            let gob = &src[row_base + gx * block_bytes..][..512];
            let x0 = gx * 64;
            let cols = 64.min(row_bytes - x0);
            if rows == 8 && cols == 64 {
                for y in 0..8 {
                    let line = &mut out[(gy * 8 + y) * row_bytes + x0..][..64];
                    for k in 0..4 {
                        let o = gob_offset(k * 16, y);
                        line[k * 16..k * 16 + 16].copy_from_slice(&gob[o..o + 16]);
                    }
                }
                continue;
            }
            // Piece p of the GOB (gob_offset inverted): 16 bytes of one row.
            for (p, piece) in gob.as_chunks::<16>().0.iter().enumerate() {
                let (x, y) = ((p / 16) * 32 + (p % 4 / 2) * 16, (p % 16 / 4) * 2 + p % 2);
                if y >= rows || x >= cols {
                    continue;
                }
                let at = (gy * 8 + y) * row_bytes + x0 + x;
                let n = 16.min(cols - x);
                out[at..at + n].copy_from_slice(&piece[..n]);
            }
        }
    }
}

/// Copies rows of `row_bytes`, one after another, into a block-linear surface; the inverse of
/// [`deswizzle`]. Bytes of the surface past the end of a row (its last GOB's padding) are left as
/// they are.
pub fn swizzle(rows: &[u8], row_bytes: usize, height: usize, block_height_log2: u32, out: &mut [u8]) {
    let gobs_per_row = row_bytes.div_ceil(64);
    let block_rows = 8 << block_height_log2;
    let block_bytes = 512 << block_height_log2;
    // Each pair of adjacent rows fills two 64-byte cache lines per GOB.
    // Write all four pieces of each line before moving to the next GOB.
    if row_bytes.is_multiple_of(64) && height.is_multiple_of(2) {
        for y in (0..height).step_by(2) {
            let row = (y / block_rows) * gobs_per_row * block_bytes + ((y % block_rows) / 8) * 512 + gob_offset(0, y);
            let (a, b) = rows[y * row_bytes..(y + 2) * row_bytes].split_at(row_bytes);
            for (i, (a, b)) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0).enumerate() {
                let at = row + i * block_bytes;
                let dst = &mut out[at..at + 320];
                for half in 0..2 {
                    let x = half * 32;
                    let line = &mut dst[half * 256..][..64];
                    line[..16].copy_from_slice(&a[x..x + 16]);
                    line[16..32].copy_from_slice(&b[x..x + 16]);
                    line[32..48].copy_from_slice(&a[x + 16..x + 32]);
                    line[48..].copy_from_slice(&b[x + 16..x + 32]);
                }
            }
        }
        return;
    }
    for y in 0..height {
        let row = (y / block_rows) * gobs_per_row * block_bytes + ((y % block_rows) / 8) * 512;
        let src = &rows[y * row_bytes..(y + 1) * row_bytes];
        for x in (0..row_bytes).step_by(16) {
            let o = row + (x / 64) * block_bytes + gob_offset(x, y);
            if x + 16 <= row_bytes {
                out[o..o + 16].copy_from_slice(&src[x..x + 16]);
            } else {
                let n = row_bytes - x;
                out[o..o + n].copy_from_slice(&src[x..x + n]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gob_offsets_cover_the_gob() {
        let mut seen = [false; 512];
        for y in 0..8 {
            for x in 0..64 {
                let o = gob_offset(x, y);
                assert!(!seen[o]);
                seen[o] = true;
            }
        }
        assert_eq!(gob_offset(16, 0), 32);
        assert_eq!(gob_offset(0, 1), 16);
        assert_eq!(gob_offset(32, 0), 256);
        assert_eq!(gob_offset(0, 2), 64);
    }

    #[test]
    fn deswizzle_round_trips() {
        // 40 pixels of 4 bytes (two GOBs and a half per row), 20 rows, blocks of 2 GOBs.
        let (row, h, bh) = (160, 20, 1);
        let size = block_linear_size(row, h, bh);
        assert_eq!(size, 3 * 2 * 1024);
        let mut src = vec![0u8; size];
        for y in 0..h {
            for x in 0..row {
                let o = (y / 16) * 3 * 1024 + (x / 64) * 1024 + ((y % 16) / 8) * 512 + gob_offset(x, y);
                src[o] = (x * 7 + y * 13) as u8;
            }
        }
        let mut out = vec![0u8; row * h];
        deswizzle(&src, row, h, bh, &mut out);
        for y in 0..h {
            for x in 0..row {
                assert_eq!(out[y * row + x], (x * 7 + y * 13) as u8, "{x},{y}");
            }
        }
    }

    #[test]
    fn deswizzle_matches_gob_offsets() {
        for (row, height, bh) in [(64, 8, 0), (160, 20, 1), (100, 37, 2), (7680, 72, 4), (36, 5, 3)] {
            let src: Vec<u8> = (0..block_linear_size(row, height, bh)).map(|i| (i * 31 % 251) as u8).collect();
            let mut out = vec![0u8; row * height];
            deswizzle(&src, row, height, bh, &mut out);
            let block_rows = 8 << bh;
            for y in 0..height {
                for x in 0..row {
                    let o = (y / block_rows) * row.div_ceil(64) * (512 << bh)
                        + (x / 64) * (512 << bh)
                        + ((y % block_rows) / 8) * 512
                        + gob_offset(x, y);
                    assert_eq!(out[y * row + x], src[o], "{row}x{height} bh {bh} at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn swizzle_row_pairs_match_individual_gob_offsets() {
        for (row, height, bh) in [(64, 2, 0), (192, 18, 1), (256, 72, 3)] {
            let rows: Vec<u8> = (0..row * height).map(|i| (i * 31 % 251) as u8).collect();
            let mut expected = vec![0xee; block_linear_size(row, height, bh)];
            let mut actual = expected.clone();
            for y in 0..height {
                for x in 0..row {
                    let block = (y >> (3 + bh)) * (row / 64) + x / 64;
                    let gob = (block << bh) + (y / 8) % (1 << bh);
                    expected[gob * 512 + gob_offset(x, y)] = rows[y * row + x];
                }
            }
            swizzle(&rows, row, height, bh, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn swizzle_inverts_deswizzle() {
        let (row, h, bh) = (100, 37, 2); // rows that end inside a GOB, a partial last block
        let size = block_linear_size(row, h, bh);
        let rows: Vec<u8> = (0..row * h).map(|i| (i * 31 % 251) as u8).collect();
        let mut surface = vec![0xeeu8; size];
        swizzle(&rows, row, h, bh, &mut surface);
        let mut back = vec![0u8; row * h];
        deswizzle(&surface, row, h, bh, &mut back);
        assert_eq!(back, rows);
        // The padding at the end of each row's last GOB is untouched.
        assert_eq!(surface[(512 << bh) + gob_offset(127, 0)], 0xee);
    }

    #[test]
    fn volumes_with_one_slice_per_block_match_the_2d_layout() {
        let (row_bytes, height) = (64, 16);
        let src: Vec<u8> = (0..block_linear_size(row_bytes, height, 1)).map(|i| (i * 7 + i / 256) as u8).collect();
        let mut a = vec![0; row_bytes * height];
        let mut b = vec![0; row_bytes * height];
        deswizzle(&src, row_bytes, height, 1, &mut a);
        deswizzle_3d(&src, row_bytes, height, 1, 1, 0, &mut b);
        assert_eq!(a, b);
        assert_eq!(block_linear_size_3d(row_bytes, height, 1, 1, 0), block_linear_size(row_bytes, height, 1));
    }

    #[test]
    fn deep_blocks_stack_slices_gob_by_gob() {
        // 64 x 8 texels of one byte, 4 slices, blocks of one GOB high and 2 deep: a block holds two slices' GOBs.
        let mut src = vec![0u8; block_linear_size_3d(64, 8, 4, 0, 1)];
        assert_eq!(src.len(), 2 * 1024);
        for z in 0..4 {
            let base = (z / 2) * 1024 + (z % 2) * 512;
            src[base + gob_offset(5, 3)] = 10 + z as u8;
        }
        let mut out = vec![0; 64 * 8 * 4];
        deswizzle_3d(&src, 64, 8, 4, 0, 1, &mut out);
        for z in 0..4 {
            assert_eq!(out[(z * 8 + 3) * 64 + 5], 10 + z as u8);
        }
    }
}
