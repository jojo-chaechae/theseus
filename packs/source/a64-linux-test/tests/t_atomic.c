// Atomic operations on every size, single-threaded: return values and memory effects of
// exchange, compare-and-exchange (success and failure, 16 bytes too), fetch-and-op and signed /
// unsigned min and max. Built twice: load/store-exclusive loops (armv8-a) and LSE (armv8.1-a).
// difftest-variant: -lse -march=armv8.1-a
#include "lib.h"

typedef unsigned __int128 u128;

#define OPS(T, NAME)                                                                               \
    __attribute__((noinline)) static void ops_##NAME(T *p, T a, T b) {                             \
        mix((u64)__atomic_exchange_n(p, a, __ATOMIC_SEQ_CST));                                     \
        mix((u64)__atomic_fetch_add(p, b, __ATOMIC_RELAXED));                                      \
        mix((u64)__atomic_fetch_sub(p, a, __ATOMIC_ACQUIRE));                                      \
        mix((u64)__atomic_fetch_and(p, (T)~b, __ATOMIC_RELEASE));                                  \
        mix((u64)__atomic_fetch_or(p, a, __ATOMIC_ACQ_REL));                                       \
        mix((u64)__atomic_fetch_xor(p, b, __ATOMIC_SEQ_CST));                                      \
        mix((u64)__atomic_fetch_max(p, a, __ATOMIC_SEQ_CST));                                      \
        mix((u64)__atomic_fetch_min(p, b, __ATOMIC_SEQ_CST));                                      \
        T e = (T)(*p + 1);                                                                          \
        mix(__atomic_compare_exchange_n(p, &e, a, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));         \
        mix((u64)e);                                                                               \
        mix(__atomic_compare_exchange_n(p, &e, b, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED) ||       \
            __atomic_compare_exchange_n(p, &e, b, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED));        \
        mix((u64)__atomic_load_n(p, __ATOMIC_ACQUIRE));                                            \
        __atomic_store_n(p, (T)(a ^ b), __ATOMIC_RELEASE);                                         \
        mix((u64)__atomic_load_n(p, __ATOMIC_SEQ_CST));                                            \
        mix((u64)__atomic_add_fetch(p, a, __ATOMIC_SEQ_CST));                                      \
    }

OPS(u8, u8)
OPS(i8, i8)
OPS(u16, u16)
OPS(i16, i16)
OPS(u32, u32)
OPS(i32, i32)
OPS(u64, u64)
OPS(i64, i64)

__attribute__((noinline)) static void cas128(u128 *p, u128 a, u128 b) {
    u128 e = *p;
    mix(__atomic_compare_exchange_n(p, &e, a, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    e = b;
    mix(__atomic_compare_exchange_n(p, &e, b, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
    mix((u64)e), mix((u64)(e >> 64));
    mix((u64)*p), mix((u64)(*p >> 64));
}

static const u64 vals[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000,
                           0xffffffff, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff,
                           0x0123456789abcdef, 0xfedcba9876543210, 0x5555555555555555};
#define NV (sizeof vals / sizeof vals[0])

int main(void) {
    static u8 m8;
    static u16 m16;
    static u32 m32;
    static u64 m64;
    static u128 m128 __attribute__((aligned(16)));
    for (u64 i = 0; i < NV; i++)
        for (u64 j = 0; j < NV; j++) {
            u64 a = opaque(vals[i]), b = opaque(vals[j]);
            m8 = (u8)b, ops_u8(&m8, (u8)a, (u8)b), ops_i8((i8 *)&m8, (i8)b, (i8)a);
            m16 = (u16)b, ops_u16(&m16, (u16)a, (u16)b), ops_i16((i16 *)&m16, (i16)b, (i16)a);
            m32 = (u32)b, ops_u32(&m32, (u32)a, (u32)b), ops_i32((i32 *)&m32, (i32)b, (i32)a);
            m64 = b, ops_u64(&m64, a, b), ops_i64((i64 *)&m64, (i64)b, (i64)a);
        }
    report("sizes");
    for (u64 i = 0; i + 1 < NV; i++) {
        m128 = (u128)vals[i] << 64 | vals[i + 1];
        cas128(&m128, (u128)vals[i + 1] << 64 | vals[i], m128);
    }
    report("cas128");
    return (int)(checksum & 0x7f);
}
