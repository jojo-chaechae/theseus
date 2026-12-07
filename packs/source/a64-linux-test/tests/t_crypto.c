// CRC32/CRC32C, the AES, SHA-1 and SHA-256 instructions, PMULL/PMULL2 (8- and 64-bit) and PMUL,
// each on pseudo-random operands, plus cache maintenance on a live buffer (no visible effect).
#include "lib.h"

typedef unsigned char v16 __attribute__((vector_size(16)));

static u64 rng = 0x9e3779b97f4a7c15ull;
static u64 rnd(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}
static v16 rv(void) {
    u64 x[2] = { rnd(), rnd() };
    v16 v;
    __builtin_memcpy(&v, x, 16);
    return v;
}
static void mv(v16 v) {
    u64 x[2];
    __builtin_memcpy(x, &v, 16);
    mix(x[0]), mix(x[1]);
}

#define EXT ".arch_extension crc\n .arch_extension aes\n .arch_extension sha2\n "

__attribute__((noinline)) static void crc(u32 acc, u64 d) {
    u32 r;
    __asm__(EXT "crc32b %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32h %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32w %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32x %w0, %w1, %x2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32cb %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32ch %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32cw %w0, %w1, %w2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
    __asm__(EXT "crc32cx %w0, %w1, %x2" : "=r"(r) : "r"(acc), "r"(d)); mix(r);
}

__attribute__((noinline)) static void crypto(v16 a, v16 b, v16 c) {
    v16 r;
    r = a; __asm__(EXT "aese %0.16b, %1.16b" : "+w"(r) : "w"(b)); mv(r);
    r = a; __asm__(EXT "aesd %0.16b, %1.16b" : "+w"(r) : "w"(b)); mv(r);
    __asm__(EXT "aesmc %0.16b, %1.16b" : "=w"(r) : "w"(a)); mv(r);
    __asm__(EXT "aesimc %0.16b, %1.16b" : "=w"(r) : "w"(a)); mv(r);
    r = a; __asm__(EXT "sha1c %q0, %s1, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    r = a; __asm__(EXT "sha1p %q0, %s1, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    r = a; __asm__(EXT "sha1m %q0, %s1, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    __asm__(EXT "sha1h %s0, %s1" : "=w"(r) : "w"(a)); mv(r);
    r = a; __asm__(EXT "sha1su0 %0.4s, %1.4s, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    r = a; __asm__(EXT "sha1su1 %0.4s, %1.4s" : "+w"(r) : "w"(b)); mv(r);
    r = a; __asm__(EXT "sha256h %q0, %q1, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    r = a; __asm__(EXT "sha256h2 %q0, %q1, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    r = a; __asm__(EXT "sha256su0 %0.4s, %1.4s" : "+w"(r) : "w"(b)); mv(r);
    r = a; __asm__(EXT "sha256su1 %0.4s, %1.4s, %2.4s" : "+w"(r) : "w"(b), "w"(c)); mv(r);
    __asm__(EXT "pmull %0.1q, %1.1d, %2.1d" : "=w"(r) : "w"(a), "w"(b)); mv(r);
    __asm__(EXT "pmull2 %0.1q, %1.2d, %2.2d" : "=w"(r) : "w"(a), "w"(b)); mv(r);
    __asm__("pmull %0.8h, %1.8b, %2.8b" : "=w"(r) : "w"(a), "w"(b)); mv(r);
    __asm__("pmull2 %0.8h, %1.16b, %2.16b" : "=w"(r) : "w"(a), "w"(b)); mv(r);
    __asm__("pmul %0.16b, %1.16b, %2.16b" : "=w"(r) : "w"(a), "w"(b)); mv(r);
    __asm__("pmul %0.8b, %1.8b, %2.8b" : "=w"(r) : "w"(a), "w"(b)); mv(r);
}

// A whole AES-128 encryption with a fixed key schedule (rounds as AESE + AESMC).
__attribute__((noinline)) static v16 aes_block(v16 s, const v16 *rk) {
    for (int i = 0; i < 9; i++) __asm__(EXT "aese %0.16b, %1.16b\n aesmc %0.16b, %0.16b" : "+w"(s) : "w"(rk[i]));
    __asm__(EXT "aese %0.16b, %1.16b" : "+w"(s) : "w"(rk[9]));
    return s ^ rk[10];
}

static u8 buf[256] __attribute__((aligned(64)));

int main(void) {
    for (int i = 0; i < 200; i++) crc((u32)rnd(), rnd());
    u32 c = 0xffffffff;
    for (u64 i = 0; i < 9; i++) {
        u32 r;
        __asm__(EXT "crc32b %w0, %w1, %w2" : "=r"(r) : "r"(c), "r"((u32)'1' + (u32)i));
        c = r;
    }
    mix(~c);
    report("crc");
    for (int i = 0; i < 200; i++) crypto(rv(), rv(), rv());
    v16 rk[11];
    for (int i = 0; i < 11; i++) rk[i] = rv();
    v16 s = rv();
    for (int i = 0; i < 50; i++) s = aes_block(s, rk), mv(s);
    report("crypto");
    for (int i = 0; i < 256; i++) buf[i] = (u8)i;
    u8 *p = buf + (opaque(0) & 63);
    __asm__ volatile("dc civac, %0\n dc cvau, %0\n dc cvac, %0\n ic ivau, %0\n dsb ish\n isb" : : "r"(p) : "memory");
    for (int i = 0; i < 256; i += 8) { u64 x; __builtin_memcpy(&x, buf + i, 8); mix(x); }
    report("cache");
    return (int)(checksum & 0x7f);
}
