//! The AArch64 instructions lifted as `gir::Op::Helper` calls, computed by the runtime: CRC32,
//! the AES, SHA-1 and SHA-256 instructions and polynomial multiplication. Semantics follow the Arm
//! ARM pseudocode; vector registers are u128 with element 0 in the low bits.

/// CRC32B/H/W/X: + log2 of the data size in bytes.
pub const CRC32: u32 = 0x100;
/// CRC32CB/H/W/X: + log2 of the data size in bytes.
pub const CRC32C: u32 = 0x110;
pub const AESE: u32 = 0x200;
pub const AESD: u32 = 0x201;
pub const AESMC: u32 = 0x202;
pub const AESIMC: u32 = 0x203;
pub const SHA1C: u32 = 0x300;
pub const SHA1P: u32 = 0x301;
pub const SHA1M: u32 = 0x302;
pub const SHA1H: u32 = 0x303;
pub const SHA1SU0: u32 = 0x304;
pub const SHA1SU1: u32 = 0x305;
pub const SHA256H: u32 = 0x310;
pub const SHA256H2: u32 = 0x311;
pub const SHA256SU0: u32 = 0x312;
pub const SHA256SU1: u32 = 0x313;
/// PMULL 8-bit: eight 8x8 -> 16-bit carry-less products from the low 64 bits of each operand.
pub const PMULL8: u32 = 0x400;
/// PMULL 64-bit: 64x64 -> 128-bit carry-less product.
pub const PMULL64: u32 = 0x401;
/// PMUL: the low 8 bits of sixteen 8x8 carry-less products.
pub const PMUL8: u32 = 0x402;
/// PACGA: a generic authentication code of two 64-bit values, with the low 32 bits zero. The
/// architecture keys it; here it is a fixed deterministic mix, so it is not the hardware value.
pub const PACGA: u32 = 0x500;

/// Compute helper `id`; `None` for an unknown id.
pub fn call(id: u32, a: &[u128; 3]) -> Option<u128> {
    Some(match id {
        CRC32..=0x103 => crc32(a[0] as u32, a[1] as u64, 1 << (id - CRC32), 0xedb8_8320) as u128,
        CRC32C..=0x113 => crc32(a[0] as u32, a[1] as u64, 1 << (id - CRC32C), 0x82f6_3b78) as u128,
        AESE => aes_sub_bytes(aes_shift_rows(a[0] ^ a[1], false), &SBOX),
        AESD => aes_sub_bytes(aes_shift_rows(a[0] ^ a[1], true), &inv_sbox()),
        AESMC => aes_mix_columns(a[0], false),
        AESIMC => aes_mix_columns(a[0], true),
        SHA1C | SHA1P | SHA1M => sha1_rounds(id, a[0], a[1] as u32, a[2]),
        SHA1H => (a[0] as u32).rotate_left(30) as u128,
        SHA1SU0 => {
            let t = (a[1] << 64) | (a[0] >> 64);
            t ^ a[0] ^ a[2]
        }
        SHA1SU1 => {
            let t = a[0] ^ (a[1] >> 32);
            let w = |i: u32| ((t >> (32 * i)) as u32).rotate_left(1);
            let w3 = w(3) ^ (t as u32).rotate_left(2);
            words([w(0), w(1), w(2), w3])
        }
        SHA256H => sha256_hash(a[0], a[1], a[2], true),
        SHA256H2 => sha256_hash(a[1], a[0], a[2], false),
        SHA256SU0 => {
            let t = (a[1] << 96) | (a[0] >> 32);
            let r: Vec<u32> = (0..4)
                .map(|e| {
                    let x = word(t, e);
                    (x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)).wrapping_add(word(a[0], e))
                })
                .collect();
            words([r[0], r[1], r[2], r[3]])
        }
        SHA256SU1 => {
            let t0 = (a[2] << 96) | (a[1] >> 32);
            let sig = |x: u32| x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10);
            let add = |x: u32, e: u32| x.wrapping_add(word(a[0], e)).wrapping_add(word(t0, e));
            let r0 = add(sig(word(a[2], 2)), 0);
            let r1 = add(sig(word(a[2], 3)), 1);
            let r2 = add(sig(r0), 2);
            let r3 = add(sig(r1), 3);
            words([r0, r1, r2, r3])
        }
        PMULL8 => (0..8).fold(0u128, |acc, i| {
            let p = clmul((a[0] >> (8 * i)) as u8 as u64, (a[1] >> (8 * i)) as u8 as u64) & 0xffff;
            acc | (p << (16 * i))
        }),
        PMULL64 => clmul(a[0] as u64, a[1] as u64),
        PMUL8 => (0..16).fold(0u128, |acc, i| {
            let p = clmul((a[0] >> (8 * i)) as u8 as u64, (a[1] >> (8 * i)) as u8 as u64) & 0xff;
            acc | (p << (8 * i))
        }),
        PACGA => pacga(a[0] as u64, a[1] as u64) as u128,
        _ => return None,
    })
}

fn pacga(x: u64, y: u64) -> u64 {
    let mut h = (x ^ y.rotate_left(17)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 29;
    h & 0xffff_ffff_0000_0000
}

/// The reflected CRC of `bytes` little-endian data bytes, without pre- or post-inversion (Arm's
/// definition, which bit-reverses everything around a plain polynomial division).
fn crc32(acc: u32, data: u64, bytes: u32, poly_reflected: u32) -> u32 {
    let mut crc = acc;
    for i in 0..bytes {
        crc ^= (data >> (8 * i)) as u8 as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (poly_reflected & (crc & 1).wrapping_neg());
        }
    }
    crc
}

fn clmul(a: u64, b: u64) -> u128 {
    (0..64).filter(|i| b >> i & 1 != 0).fold(0u128, |acc, i| acc ^ ((a as u128) << i))
}

fn word(v: u128, i: u32) -> u32 {
    (v >> (32 * i)) as u32
}

fn words(w: [u32; 4]) -> u128 {
    w.iter().enumerate().fold(0, |acc, (i, &x)| acc | (x as u128) << (32 * i))
}

fn sha1_rounds(id: u32, x: u128, y: u32, w: u128) -> u128 {
    let (mut x, mut y) = (x, y);
    for e in 0..4 {
        let (b, c, d) = (word(x, 1), word(x, 2), word(x, 3));
        let t = match id {
            SHA1C => ((c ^ d) & b) ^ d,
            SHA1P => b ^ c ^ d,
            _ => (b & c) | ((b | c) & d),
        };
        y = y.wrapping_add(word(x, 0).rotate_left(5)).wrapping_add(t).wrapping_add(word(w, e));
        let x1 = word(x, 1).rotate_left(30);
        x = (x & !(0xffff_ffffu128 << 32)) | (x1 as u128) << 32;
        // <Y, X> = ROL(Y:X, 32)
        let top = word(x, 3);
        x = (x << 32) | y as u128;
        y = top;
    }
    x
}

fn sha256_hash(x: u128, y: u128, w: u128, part1: bool) -> u128 {
    let (mut x, mut y) = (x, y);
    for e in 0..4 {
        let (y0, y1, y2) = (word(y, 0), word(y, 1), word(y, 2));
        let chs = ((y1 ^ y2) & y0) ^ y2;
        let (x0, x1, x2) = (word(x, 0), word(x, 1), word(x, 2));
        let maj = (x0 & x1) | ((x0 | x1) & x2);
        let sigma1 = y0.rotate_right(6) ^ y0.rotate_right(11) ^ y0.rotate_right(25);
        let sigma0 = x0.rotate_right(2) ^ x0.rotate_right(13) ^ x0.rotate_right(22);
        let t = word(y, 3).wrapping_add(sigma1).wrapping_add(chs).wrapping_add(word(w, e));
        let x3 = t.wrapping_add(word(x, 3));
        let y3 = t.wrapping_add(sigma0).wrapping_add(maj);
        x = (x & !(0xffff_ffffu128 << 96)) | (x3 as u128) << 96;
        y = (y & !(0xffff_ffffu128 << 96)) | (y3 as u128) << 96;
        // <Y, X> = ROL(Y:X, 32)
        let (xt, yt) = (word(x, 3), word(y, 3));
        x = (x << 32) | yt as u128;
        y = (y << 32) | xt as u128;
    }
    if part1 { x } else { y }
}

const SBOX: [u8; 256] = {
    // Generated from the GF(2^8) inverse and the affine map at compile time.
    let mut s = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let inv = if i == 0 { 0 } else { gf_inv(i as u8) };
        let mut x = inv;
        let mut r = inv;
        let mut k = 0;
        while k < 4 {
            x = x.rotate_left(1);
            r ^= x;
            k += 1;
        }
        s[i] = r ^ 0x63;
        i += 1;
    }
    s
};

const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

const fn gf_inv(a: u8) -> u8 {
    // a^254
    let mut r = 1u8;
    let mut i = 0;
    while i < 254 {
        r = gf_mul(r, a);
        i += 1;
    }
    r
}

fn inv_sbox() -> [u8; 256] {
    let mut s = [0u8; 256];
    for (i, &x) in SBOX.iter().enumerate() {
        s[x as usize] = i as u8;
    }
    s
}

fn bytes(v: u128) -> [u8; 16] {
    v.to_le_bytes()
}

/// State byte i is row i % 4, column i / 4.
fn aes_shift_rows(v: u128, inverse: bool) -> u128 {
    let b = bytes(v);
    let mut o = [0u8; 16];
    for c in 0..4 {
        for r in 0..4 {
            let src = if inverse { (c + 4 - r) % 4 } else { (c + r) % 4 };
            o[r + 4 * c] = b[r + 4 * src];
        }
    }
    u128::from_le_bytes(o)
}

fn aes_sub_bytes(v: u128, sbox: &[u8; 256]) -> u128 {
    u128::from_le_bytes(bytes(v).map(|x| sbox[x as usize]))
}

fn aes_mix_columns(v: u128, inverse: bool) -> u128 {
    let b = bytes(v);
    let m: [u8; 4] = if inverse { [14, 11, 13, 9] } else { [2, 3, 1, 1] };
    let mut o = [0u8; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[r + 4 * c] = (0..4).fold(0, |acc, k| acc ^ gf_mul(m[(k + 4 - r) % 4], b[k + 4 * c]));
        }
    }
    u128::from_le_bytes(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(id: u32, a: u128, b: u128, c: u128) -> u128 {
        call(id, &[a, b, c]).unwrap()
    }

    fn be(s: &str) -> u128 {
        // FIPS byte strings: first byte is state byte 0, the low byte of the register.
        let mut b = [0u8; 16];
        for i in 0..16 {
            b[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        u128::from_le_bytes(b)
    }

    #[test]
    fn crc() {
        let msg = b"123456789";
        let run = |base: u32| {
            let mut c = 0xffff_ffffu32;
            // One byte at a time, then the same with a word and a doubleword.
            for &b in msg {
                c = h(base, c as u128, b as u128, 0) as u32;
            }
            let mut d = 0xffff_ffffu32;
            d = h(base + 3, d as u128, u64::from_le_bytes(msg[..8].try_into().unwrap()) as u128, 0) as u32;
            d = h(base, d as u128, msg[8] as u128, 0) as u32;
            assert_eq!(c, d);
            !c
        };
        assert_eq!(run(CRC32), 0xcbf4_3926);
        assert_eq!(run(CRC32C), 0xe306_9283);
    }

    #[test]
    fn aes_fips197() {
        // AES-128 key expansion, then the cipher as Arm code does it: AESE + AESMC per round.
        let key = be("000102030405060708090a0b0c0d0e0f");
        let mut rk = vec![key];
        let mut rcon = 1u8;
        for _ in 0..10 {
            let p = bytes(*rk.last().unwrap());
            let mut w = [p[13], p[14], p[15], p[12]].map(|x| SBOX[x as usize]);
            w[0] ^= rcon;
            rcon = gf_mul(rcon, 2);
            let mut n = [0u8; 16];
            for i in 0..16 {
                n[i] = p[i] ^ if i < 4 { w[i] } else { n[i - 4] };
            }
            rk.push(u128::from_le_bytes(n));
        }
        let mut s = be("00112233445566778899aabbccddeeff");
        for r in &rk[..9] {
            s = h(AESMC, h(AESE, s, *r, 0), 0, 0);
        }
        s = h(AESE, s, rk[9], 0) ^ rk[10];
        assert_eq!(s, be("69c4e0d86a7b0430d8cdb78070b4c55a"));
        let x = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        assert_eq!(h(AESD, h(AESE, x, 0, 0), 0, 0), x);
        assert_eq!(h(AESIMC, h(AESMC, x, 0, 0), 0, 0), x);
    }

    #[test]
    fn sha256_abc() {
        // One block of "abc" through Arm's SHA256 instruction sequence.
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
            0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
            0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
            0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut block = [0u32; 16];
        block[0] = 0x61626380;
        block[15] = 24;
        let mut m: Vec<u128> =
            (0..4).map(|i| words([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]])).collect();
        let (s0, s1) = (
            words([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a]),
            words([0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]),
        );
        let (mut a, mut b) = (s0, s1);
        for i in 0..16 {
            let k = words([K[4 * i], K[4 * i + 1], K[4 * i + 2], K[4 * i + 3]]);
            let wk = words([0, 1, 2, 3].map(|e| word(m[i % 4], e).wrapping_add(word(k, e))));
            let a0 = a;
            a = h(SHA256H, a, b, wk);
            b = h(SHA256H2, b, a0, wk);
            if i < 12 {
                let n = h(SHA256SU0, m[i % 4], m[(i + 1) % 4], 0);
                m[i % 4] = h(SHA256SU1, n, m[(i + 2) % 4], m[(i + 3) % 4]);
            }
        }
        let add = |x: u128, y: u128| words([0, 1, 2, 3].map(|e| word(x, e).wrapping_add(word(y, e))));
        let (r0, r1) = (add(a, s0), add(b, s1));
        let digest: Vec<u32> = (0..4).map(|e| word(r0, e)).chain((0..4).map(|e| word(r1, e))).collect();
        assert_eq!(
            digest,
            [0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad]
        );
    }

    #[test]
    fn sha1_abc() {
        let mut block = [0u32; 16];
        block[0] = 0x61626380;
        block[15] = 24;
        let mut m: Vec<u128> =
            (0..4).map(|i| words([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]])).collect();
        let abcd0 = words([0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476]);
        let e0 = 0xc3d2e1f0u32;
        let k = [0x5a827999u32, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6];
        let (mut abcd, mut e) = (abcd0, e0);
        for i in 0..20 {
            let kk = k[i / 5];
            let wk = words([0, 1, 2, 3].map(|j| word(m[i % 4], j).wrapping_add(kk)));
            let enext = h(SHA1H, abcd, 0, 0) as u32;
            let op = [SHA1C, SHA1P, SHA1M, SHA1P][i / 5];
            abcd = h(op, abcd, e as u128, wk);
            e = enext;
            if i < 16 {
                let t = h(SHA1SU0, m[i % 4], m[(i + 1) % 4], m[(i + 2) % 4]);
                m[i % 4] = h(SHA1SU1, t, m[(i + 3) % 4], 0);
            }
        }
        let d: Vec<u32> =
            (0..4).map(|j| word(abcd, j).wrapping_add(word(abcd0, j))).chain([e.wrapping_add(e0)]).collect();
        assert_eq!(d, [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d]);
    }

    #[test]
    fn pmull() {
        assert_eq!(h(PMULL64, 0b1011, 0b11, 0), 0b11101);
        assert_eq!(h(PMULL64, 1 << 63, 1 << 63, 0), 1 << 126);
        assert_eq!(h(PMULL8, 0xff03, 0xff03, 0), 0x5555_0005);
        assert_eq!(h(PMUL8, 0xff03, 0xff03, 0), 0x5505);
    }

    #[test]
    fn pacga_low_bits_zero() {
        for i in 0..64u128 {
            let v = h(PACGA, i * 0x1234_5678_9abc, i, 0);
            assert_eq!(v as u64 & 0xffff_ffff, 0);
            assert_eq!(v, h(PACGA, i * 0x1234_5678_9abc, i, 0));
        }
    }
}
