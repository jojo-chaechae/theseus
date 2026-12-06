// Integer arithmetic, flags, shifts, bit operations, widening multiplies, division.
#include "lib.h"

static const u64 vals[] = {
    0, 1, 2, 3, 7, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff,
    0x100000000, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff, 0xfffffffffffffffe,
    0xdeadbeefcafebabe, 0x0123456789abcdef, 0x5555555555555555, 0xaaaaaaaaaaaaaaaa, 41, 1000003,
    0x8000000000000001, 0xfffffffe00000001,
};
#define N (sizeof vals / sizeof vals[0])

__attribute__((noinline)) static void arith64(u64 a, u64 b) {
    mix(a + b); mix(a - b); mix(a * b);
    mix((u64)(((unsigned __int128)a * b) >> 64));
    mix((u64)(((__int128)(i64)a * (i64)b) >> 64));
    if (b) { mix(a / b); mix(a % b); }
    if (b && !((i64)a == (i64)0x8000000000000000 && (i64)b == -1)) { mix((u64)((i64)a / (i64)b)); mix((u64)((i64)a % (i64)b)); }
    mix(a << (b & 63)); mix(a >> (b & 63)); mix((u64)((i64)a >> (b & 63)));
    mix((a >> (b & 63)) | (a << ((64 - (b & 63)) & 63)));
    mix(a & b); mix(a | b); mix(a ^ b); mix(a & ~b); mix(a | ~b); mix(a ^ ~b);
    mix(a < b); mix((i64)a < (i64)b); mix(a <= b); mix((i64)a >= (i64)b); mix(a == b);
    mix(a > b ? a : b); mix((i64)a < (i64)b ? a : b); mix(a == b ? a + 1 : b);
    mix(a ? (u64)__builtin_clzll(a) : 64); mix(a ? (u64)__builtin_ctzll(a) : 64);
    mix(__builtin_bitreverse64(a)); mix(__builtin_bswap64(a)); mix((u64)__builtin_popcountll(a));
    mix((u64)(i64)(i8)a); mix((u64)(i64)(i16)a); mix((u64)(i64)(i32)a);
    mix((u8)a); mix((u16)a); mix((u32)a);
    mix((a >> 13) & 0x3ff); mix((u64)(((i64)a << 7) >> 20));
    mix((a & ~0xff00ull) | ((b & 0xff) << 8));
    u64 r; mix(__builtin_add_overflow((i64)a, (i64)b, (i64 *)&r)); mix(r);
    mix(__builtin_sub_overflow(a, b, &r)); mix(r);
    mix(__builtin_mul_overflow((i64)a, (i64)b, (i64 *)&r)); mix(r);
}

__attribute__((noinline)) static void arith32(u32 a, u32 b) {
    mix(a + b); mix(a - b); mix(a * b);
    mix((u32)(((u64)a * b) >> 32)); mix((u64)((i64)(i32)a * (i32)b));
    if (b) { mix(a / b); mix(a % b); }
    if (b && !((i32)a == (i32)0x80000000 && (i32)b == -1)) mix((u32)((i32)a / (i32)b));
    mix(a << (b & 31)); mix(a >> (b & 31)); mix((u32)((i32)a >> (b & 31)));
    mix((a >> (b & 31)) | (a << ((32 - (b & 31)) & 31)));
    mix(a < b); mix((i32)a < (i32)b); mix((i32)a > (i32)b ? a : b);
    mix(a ? (u64)__builtin_clz(a) : 32); mix(__builtin_bitreverse32(a)); mix(__builtin_bswap32(a));
    mix(__builtin_bswap16((u16)a)); mix((u64)(i32)(i16)a);
    mix((a & 0xf0f0f0f0) >> 4 | (a & 0x0f0f0f0f) << 4);
}

__attribute__((noinline)) static u64 add128(u64 alo, u64 ahi, u64 blo, u64 bhi) {
    unsigned __int128 a = ((unsigned __int128)ahi << 64) | alo;
    unsigned __int128 b = ((unsigned __int128)bhi << 64) | blo;
    unsigned __int128 s = a + b, d = a - b;
    return (u64)s ^ (u64)(s >> 64) ^ (u64)d * 3 ^ (u64)(d >> 64);
}

int main(void) {
    for (u64 i = 0; i < N; i++)
        for (u64 j = 0; j < N; j++) arith64(opaque(vals[i]), opaque(vals[j]));
    report("arith64");
    for (u64 i = 0; i < N; i++)
        for (u64 j = 0; j < N; j++) arith32((u32)opaque(vals[i]), (u32)opaque(vals[j] >> 3));
    report("arith32");
    for (u64 i = 0; i + 3 < N; i++) mix(add128(opaque(vals[i]), vals[i + 1], vals[i + 2], vals[i + 3]));
    report("add128");
    return (int)(checksum & 0x7f);
}
