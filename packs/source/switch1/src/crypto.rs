//! AES modes as the Switch uses them: ECB for key unwrapping, XTS with a big-endian sector tweak
//! (NCA headers), CTR with the section counter in the high half and the byte offset / 16 in the
//! low half (NCA sections).

use aes::Aes128;
use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit, generic_array::GenericArray};

pub fn ecb_decrypt(key: &[u8; 16], data: &mut [u8]) {
    let c = Aes128::new(GenericArray::from_slice(key));
    for b in data.as_chunks_mut::<16>().0 {
        c.decrypt_block(GenericArray::from_mut_slice(b));
    }
}

/// Decrypt whole sectors, the first being sector `first`.
pub fn xts_decrypt(key: &[u8; 32], data: &mut [u8], sector_size: usize, first: u64) {
    let k1 = Aes128::new(GenericArray::from_slice(&key[..16]));
    let k2 = Aes128::new(GenericArray::from_slice(&key[16..]));
    for (i, sector) in data.chunks_mut(sector_size).enumerate() {
        let mut t = GenericArray::from(((first + i as u64) as u128).to_be_bytes());
        k2.encrypt_block(&mut t);
        for b in sector.as_chunks_mut::<16>().0 {
            for j in 0..16 {
                b[j] ^= t[j];
            }
            k1.decrypt_block(GenericArray::from_mut_slice(b));
            for j in 0..16 {
                b[j] ^= t[j];
            }
            // Multiply the tweak by x in GF(2^128), little-endian bytes.
            let mut carry = 0u8;
            for x in t.iter_mut() {
                let c = *x >> 7;
                *x = (*x << 1) | carry;
                carry = c;
            }
            if carry != 0 {
                t[0] ^= 0x87;
            }
        }
    }
}

/// Decrypt (or encrypt) `data`, which starts at byte `offset` of the counter's stream.
pub fn ctr_apply(key: &[u8; 16], upper: u64, offset: u64, data: &mut [u8]) {
    let c = Aes128::new(GenericArray::from_slice(key));
    let mut pos = offset;
    let mut i = 0;
    while i < data.len() {
        let mut ctr = [0u8; 16];
        ctr[..8].copy_from_slice(&upper.to_be_bytes());
        ctr[8..].copy_from_slice(&(pos / 16).to_be_bytes());
        let mut ks = GenericArray::from(ctr);
        c.encrypt_block(&mut ks);
        let skip = (pos % 16) as usize;
        let n = (16 - skip).min(data.len() - i);
        for j in 0..n {
            data[i + j] ^= ks[skip + j];
        }
        i += n;
        pos += n as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::hex;

    #[test]
    fn xts_ieee1619_vector_1() {
        // Sector 0: the big-endian and little-endian tweaks agree.
        let mut d = hex("917cf69ebd68b2ec9b9fe9a3eadda692cd43d2f59598ed858c02c2652fbf922e").unwrap();
        xts_decrypt(&[0; 32], &mut d, 32, 0);
        assert_eq!(d, vec![0; 32]);
    }

    #[test]
    fn ctr_is_an_involution_at_any_offset() {
        let key = [7u8; 16];
        let mut whole = (0..100u8).collect::<Vec<_>>();
        ctr_apply(&key, 0x1234, 0x40, &mut whole);
        let mut part = (37..100u8).collect::<Vec<_>>();
        ctr_apply(&key, 0x1234, 0x40 + 37, &mut part);
        assert_eq!(part, whole[37..]);
        ctr_apply(&key, 0x1234, 0x40, &mut whole);
        assert_eq!(whole, (0..100u8).collect::<Vec<_>>());
    }

    #[test]
    fn ecb_fips197() {
        let key: [u8; 16] = hex("000102030405060708090a0b0c0d0e0f").unwrap().try_into().unwrap();
        let mut d = hex("69c4e0d86a7b0430d8cdb78070b4c55a").unwrap();
        ecb_decrypt(&key, &mut d);
        assert_eq!(d, hex("00112233445566778899aabbccddeeff").unwrap());
    }
}
