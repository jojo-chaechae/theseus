// Scalar floating point: arithmetic, fused multiply-add, min/max, compares and conditional
// selects, rounding, conversions to and from integers (saturating, every rounding mode,
// fixed point), between precisions and to/from binary16, and the FP immediates. NaN results are
// printed as "nan" (GIR leaves NaN payloads unspecified).
#include "lib.h"

typedef union { float f; u32 u; } F32;
typedef union { double d; u64 u; } F64;

static float fv(u32 u) { F32 x; x.u = (u32)opaque(u); return x.f; }
static double dv(u64 u) { F64 x; x.u = opaque(u); return x.d; }

static void mf(float f) {
    F32 x; x.f = f;
    mix(f != f ? 0x7fc00000u : x.u);
}
static void mh(u16 h) { mix((h & 0x7c00) == 0x7c00 && (h & 0x3ff) ? 0x7e00 : h); }
static void md(double d) {
    F64 x; x.d = d;
    mix(d != d ? 0x7ff8000000000000ull : x.u);
}

static const u32 fbits[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3fc00000, 0x40200000, 0xc0200000, 0x3dcccccd,
    0x7149f2ca, 0xf149f2ca, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0x00000001, 0x000fffff,
    0x4f000000, 0xcf000000, 0x5f000000, 0x4f800000, 0x477fe000, 0x3727c5ac, 0x40490fdb, 0xbf000000,
    0x3f000001, 0x4b000001, 0xcb7fffff, 0x7fa00000, 0x00800000, 0x40400000,
};
static const u64 dbits[] = {
    0x0000000000000000, 0x8000000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3ff8000000000000,
    0x4004000000000000, 0xc004000000000000, 0x3fb999999999999a, 0x7fefffffffffffff, 0x7ff0000000000000,
    0xfff0000000000000, 0x7ff8000000000000, 0x0000000000000001, 0x41e0000000000000, 0xc1e0000000000000,
    0x43e0000000000000, 0x43f0000000000000, 0x400921fb54442d18, 0x3fe0000000000001, 0x4330000000000001,
    0x37e1000000000000, 0x47f0000000000000, 0x7ff4000000000000, 0x0010000000000000, 0x40dfffc000000000,
};
#define NF (sizeof fbits / sizeof fbits[0])
#define ND (sizeof dbits / sizeof dbits[0])

__attribute__((noinline)) static void f2(float a, float b, float c) {
    mf(a + b); mf(a - b); mf(a * b); mf(a / b); mf(__builtin_fmaf(a, b, c)); mf(__builtin_fmaf(-a, b, c));
    mf(-__builtin_fmaf(a, b, c)); mf(__builtin_fmaf(a, b, -c)); mf(-(a * b));
    mf(__builtin_fminf(a, b)); mf(__builtin_fmaxf(a, b));
    float mn, mx;
    __asm__("fmin %s0, %s1, %s2" : "=w"(mn) : "w"(a), "w"(b));
    __asm__("fmax %s0, %s1, %s2" : "=w"(mx) : "w"(a), "w"(b));
    mf(mn); mf(mx);
    mix(a < b); mix(a <= b); mix(a == b); mix(a > b); mix(a >= b); mix(a != b); mix(__builtin_isunordered(a, b));
    mf(a < b ? a : c); mf(a == b ? b : c);
    mix(a < b && b < c); mix(a == b || c > a);
    u64 nzcv;
    __asm__("fcmp %s1, %s2\n mrs %0, nzcv" : "=r"(nzcv) : "w"(a), "w"(b));
    mix(nzcv);
    __asm__("fcmpe %s1, #0.0\n mrs %0, nzcv" : "=r"(nzcv) : "w"(a));
    mix(nzcv);
}

__attribute__((noinline)) static void d2(double a, double b, double c) {
    md(a + b); md(a - b); md(a * b); md(a / b); md(__builtin_fma(a, b, c)); md(__builtin_fma(-a, b, -c));
    md(__builtin_fmin(a, b)); md(__builtin_fmax(a, b));
    double mn, mx;
    __asm__("fmin %d0, %d1, %d2" : "=w"(mn) : "w"(a), "w"(b));
    __asm__("fmax %d0, %d1, %d2" : "=w"(mx) : "w"(a), "w"(b));
    md(mn); md(mx);
    mix(a < b); mix(a <= b); mix(a == b); mix(__builtin_isunordered(a, b));
    md(a > b ? a : c);
    u64 nzcv;
    __asm__("fcmp %d1, %d2\n mrs %0, nzcv" : "=r"(nzcv) : "w"(a), "w"(b));
    mix(nzcv);
    __asm__("cmp xzr, xzr\n fccmp %d1, %d2, #5, ne\n mrs %0, nzcv" : "=r"(nzcv) : "w"(a), "w"(b));
    mix(nzcv);
    __asm__("cmp xzr, xzr\n fccmp %d1, %d2, #5, eq\n mrs %0, nzcv" : "=r"(nzcv) : "w"(a), "w"(b));
    mix(nzcv);
}

#define CVT(insn, rt, ft, v)                                         \
    do {                                                             \
        u64 r_;                                                      \
        __asm__(insn " %" rt "0, %" ft "1" : "=r"(r_) : "w"(v));     \
        mix(r_);                                                     \
    } while (0)

__attribute__((noinline)) static void f1(float a) {
    mf(__builtin_sqrtf(a)); mf(__builtin_fabsf(a)); mf(-a);
    mf(__builtin_floorf(a)); mf(__builtin_ceilf(a)); mf(__builtin_truncf(a)); mf(__builtin_roundf(a));
    mf(__builtin_rintf(a)); mf(__builtin_nearbyintf(a)); mf(__builtin_roundevenf(a));
    md((double)a);
    CVT("fcvtzs", "w", "s", a); CVT("fcvtzu", "w", "s", a); CVT("fcvtzs", "x", "s", a); CVT("fcvtzu", "x", "s", a);
    CVT("fcvtns", "w", "s", a); CVT("fcvtnu", "x", "s", a); CVT("fcvtms", "x", "s", a); CVT("fcvtmu", "w", "s", a);
    CVT("fcvtps", "w", "s", a); CVT("fcvtpu", "x", "s", a); CVT("fcvtas", "x", "s", a); CVT("fcvtau", "w", "s", a);
    u64 r;
    __asm__("fcvtzs %w0, %s1, #8" : "=r"(r) : "w"(a)); mix(r);
    __asm__("fcvtzu %x0, %s1, #33" : "=r"(r) : "w"(a)); mix(r);
    __fp16 h = (__fp16)a;
    u16 hb; __builtin_memcpy(&hb, &h, 2); mh(hb);
    mf((float)h);
}

__attribute__((noinline)) static void d1(double a) {
    md(__builtin_sqrt(a)); md(__builtin_fabs(a)); md(__builtin_floor(a)); md(__builtin_ceil(a));
    md(__builtin_trunc(a)); md(__builtin_round(a)); md(__builtin_rint(a));
    mf((float)a);
    CVT("fcvtzs", "w", "d", a); CVT("fcvtzu", "x", "d", a); CVT("fcvtzs", "x", "d", a); CVT("fcvtns", "w", "d", a);
    CVT("fcvtms", "x", "d", a); CVT("fcvtpu", "w", "d", a); CVT("fcvtas", "w", "d", a);
    u64 r;
    __asm__("fcvtzs %x0, %d1, #16" : "=r"(r) : "w"(a)); mix(r);
    __fp16 h;
    __asm__("fcvt %h0, %d1" : "=w"(h) : "w"(a));
    u16 hb; __builtin_memcpy(&hb, &h, 2); mh(hb);
    double back;
    __asm__("fcvt %d0, %h1" : "=w"(back) : "w"(h));
    md(back);
}

__attribute__((noinline)) static void ints(u64 x) {
    mf((float)(i64)x); mf((float)x); mf((float)(i32)x); mf((float)(u32)x);
    md((double)(i64)x); md((double)x); md((double)(i32)x); md((double)(u32)x);
    float f;
    __asm__("scvtf %s0, %w1, #4" : "=w"(f) : "r"(x)); mf(f);
    double d;
    __asm__("ucvtf %d0, %x1, #60" : "=w"(d) : "r"(x)); md(d);
    // FMOV between register files, including the upper half of a V register.
    u64 back;
    __asm__("fmov d0, %x1\n fmov v0.d[1], %x1\n fmov %x0, v0.d[1]" : "=r"(back) : "r"(x ^ 0x5a5a) : "v0");
    mix(back);
    u32 w;
    __asm__("fmov s1, %w1\n fmov %w0, s1" : "=r"(w) : "r"(x) : "v1");
    mix(w);
}

__attribute__((noinline)) static void imm(void) {
    float a = fv(0x3f800000);
    mf(a * 0.5f); mf(a + 2.0f); mf(a - 31.0f); mf(a * -0.125f); mf(a + 1.9375f);
    double b = dv(0x3ff0000000000000);
    md(b * 0.25); md(b - 17.0); md(b + 0.1);
}

int main(void) {
    for (u64 i = 0; i < NF; i++) {
        f1(fv(fbits[i]));
        for (u64 j = 0; j < NF; j++) f2(fv(fbits[i]), fv(fbits[j]), fv(fbits[(i + j) % NF]));
    }
    report("float");
    for (u64 i = 0; i < ND; i++) {
        d1(dv(dbits[i]));
        for (u64 j = 0; j < ND; j++) d2(dv(dbits[i]), dv(dbits[j]), dv(dbits[(i * 7 + j) % ND]));
    }
    report("double");
    static const u64 iv[] = { 0, 1, 0xffffffffffffffff, 0x7fffffffffffffff, 0x8000000000000000, 0x80000000,
                              0x7fffffff, 0xffffffff, 0x123456789abcdef, 16777217, 9007199254740993ull, 0xfffffff0 };
    for (u64 i = 0; i < sizeof iv / sizeof iv[0]; i++) ints(iv[i]);
    imm();
    report("conversions");
    return (int)(checksum & 0x7f);
}
