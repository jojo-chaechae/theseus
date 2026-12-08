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

/// Copies a block-linear surface into rows of `row_bytes`, one after another.
pub fn deswizzle(src: &[u8], row_bytes: usize, height: usize, block_height_log2: u32, out: &mut [u8]) {
    let gobs_per_row = row_bytes.div_ceil(64);
    let block_rows = 8 << block_height_log2;
    let block_bytes = 512 << block_height_log2;
    for y in 0..height {
        let row = (y / block_rows) * gobs_per_row * block_bytes + ((y % block_rows) / 8) * 512;
        let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
        // 16 bytes at a time: a 16-byte piece of a row is contiguous inside its GOB.
        for x in (0..row_bytes).step_by(16) {
            let o = row + (x / 64) * block_bytes + gob_offset(x, y);
            let n = 16.min(row_bytes - x);
            dst[x..x + n].copy_from_slice(&src[o..o + n]);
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
    for y in 0..height {
        let row = (y / block_rows) * gobs_per_row * block_bytes + ((y % block_rows) / 8) * 512;
        let src = &rows[y * row_bytes..(y + 1) * row_bytes];
        for x in (0..row_bytes).step_by(16) {
            let o = row + (x / 64) * block_bytes + gob_offset(x, y);
            let n = 16.min(row_bytes - x);
            out[o..o + n].copy_from_slice(&src[x..x + n]);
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
}
