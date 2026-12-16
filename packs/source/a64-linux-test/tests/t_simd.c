// Advanced SIMD through arm_neon.h: integer and FP three-same, long/wide/narrow, two-register
// misc, across-lanes, shifts by immediate and register, by-element, permutes, table lookups,
// lane moves, immediates and the structure loads and stores. FP results are mixed lane by lane
// with NaNs made canonical (GIR leaves NaN payloads unspecified).
#include "lib.h"
#include <arm_neon.h>

static u8 in[8][64] __attribute__((aligned(16)));

static void mixq(uint8x16_t v) {
    u64 x[2];
    vst1q_u8((u8 *)x, v);
    mix(x[0]), mix(x[1]);
}
static void mixd(uint8x8_t v) {
    u64 x;
    vst1_u8((u8 *)&x, v);
    mix(x);
}
static void mixf(float32x4_t v) {
    float f[4];
    vst1q_f32(f, v);
    for (int i = 0; i < 4; i++) {
        u32 u;
        __builtin_memcpy(&u, &f[i], 4);
        mix(f[i] != f[i] ? 0x7fc00000u : u);
    }
}
static void mixdbl(float64x2_t v) {
    double f[2];
    vst1q_f64(f, v);
    for (int i = 0; i < 2; i++) {
        u64 u;
        __builtin_memcpy(&u, &f[i], 8);
        mix(f[i] != f[i] ? 0x7ff8000000000000ull : u);
    }
}
#define MQ(v) mixq(vreinterpretq_u8_s8(vreinterpretq_s8_u8((uint8x16_t)(v))))
#define MD(v) mixd((uint8x8_t)(v))

__attribute__((noinline)) static void int_same(const u8 *pa, const u8 *pb, const u8 *pc) {
    int8x16_t a = vld1q_s8((const i8 *)pa), b = vld1q_s8((const i8 *)pb), c = vld1q_s8((const i8 *)pc);
    int16x8_t ah = vreinterpretq_s16_s8(a), bh = vreinterpretq_s16_s8(b), ch = vreinterpretq_s16_s8(c);
    int32x4_t as = vreinterpretq_s32_s8(a), bs = vreinterpretq_s32_s8(b), cs = vreinterpretq_s32_s8(c);
    int64x2_t ad = vreinterpretq_s64_s8(a), bd = vreinterpretq_s64_s8(b);
    uint8x16_t au = vreinterpretq_u8_s8(a), bu = vreinterpretq_u8_s8(b), cu = vreinterpretq_u8_s8(c);
    uint16x8_t ahu = vreinterpretq_u16_s8(a), bhu = vreinterpretq_u16_s8(b);
    uint32x4_t asu = vreinterpretq_u32_s8(a), bsu = vreinterpretq_u32_s8(b);
    MQ(vaddq_s8(a, b)); MQ(vsubq_s16(ah, bh)); MQ(vmulq_s32(as, bs)); MQ(vmlaq_s16(ch, ah, bh)); MQ(vmlsq_s32(cs, as, bs));
    MQ(vaddq_s64(ad, bd)); MQ(vsubq_s64(ad, bd)); MQ(vmulq_u8(au, bu));
    MQ(vandq_s8(a, b)); MQ(vorrq_s8(a, b)); MQ(veorq_s8(a, b)); MQ(vbicq_s8(a, b)); MQ(vornq_s8(a, b));
    MQ(vbslq_u8(cu, au, bu));
    uint8x16_t r = cu;
    __asm__("bit %0.16b, %1.16b, %2.16b" : "+w"(r) : "w"(au), "w"(bu)); MQ(r);
    r = cu;
    __asm__("bif %0.16b, %1.16b, %2.16b" : "+w"(r) : "w"(au), "w"(bu)); MQ(r);
    MQ(vmaxq_s8(a, b)); MQ(vminq_u16(ahu, bhu)); MQ(vmaxq_u32(asu, bsu)); MQ(vminq_s32(as, bs));
    MQ(vabdq_s8(a, b)); MQ(vabdq_u16(ahu, bhu)); MQ(vabaq_s32(cs, as, bs)); MQ(vabaq_u8(cu, au, bu));
    MQ(vhaddq_s8(a, b)); MQ(vhaddq_u32(asu, bsu)); MQ(vrhaddq_s16(ah, bh)); MQ(vrhaddq_u8(au, bu));
    MQ(vhsubq_s32(as, bs)); MQ(vhsubq_u8(au, bu));
    MQ(vqaddq_s8(a, b)); MQ(vqaddq_u16(ahu, bhu)); MQ(vqsubq_s32(as, bs)); MQ(vqsubq_u8(au, bu)); MQ(vqaddq_s64(ad, bd));
    MQ(vceqq_s8(a, b)); MQ(vcgtq_s16(ah, bh)); MQ(vcgeq_s32(as, bs)); MQ(vcgtq_u8(au, bu)); MQ(vcgeq_u16(ahu, bhu));
    MQ(vtstq_s8(a, b)); MQ(vceqq_s64(ad, bd)); MQ(vcgtq_s64(ad, bd));
    // Shift by register: the low byte of each lane of b, signed.
    int8x16_t sh8 = vshrq_n_s8(b, 3);
    int16x8_t sh16 = vmovl_s8(vget_low_s8(vshrq_n_s8(b, 2)));
    int32x4_t sh32 = vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(vshrq_n_s8(b, 1)))));
    MQ(vshlq_s8(a, sh8)); MQ(vshlq_u8(au, sh8)); MQ(vshlq_s16(ah, sh16)); MQ(vshlq_u32(asu, sh32));
    MQ(vrshlq_s8(a, sh8)); MQ(vrshlq_u16(ahu, sh16)); MQ(vrshlq_s32(as, sh32));
    MQ(vqshlq_s8(a, sh8)); MQ(vqshlq_u8(au, sh8)); MQ(vqshlq_s16(ah, sh16)); MQ(vqshlq_u32(asu, sh32));
    MQ(vqrshlq_s8(a, sh8)); MQ(vqrshlq_u16(ahu, sh16)); MQ(vqrshlq_s32(as, sh32)); MQ(vqrshlq_u8(au, vnegq_s8(sh8)));
    MQ(vqshlq_s64(ad, vreinterpretq_s64_s32(sh32))); MQ(vqrshlq_u64(vreinterpretq_u64_s8(a), vnegq_s64(vreinterpretq_s64_s32(sh32))));
    MQ(vshlq_s64(ad, vreinterpretq_s64_s32(vandq_s32(sh32, vdupq_n_s32(0x7f)))));
    MQ(vpaddq_s8(a, b)); MQ(vpaddq_s32(as, bs)); MQ(vpmaxq_s16(ah, bh)); MQ(vpminq_u8(au, bu)); MQ(vpaddq_s64(ad, bd));
    MQ(vqdmulhq_s16(ah, bh)); MQ(vqrdmulhq_s32(as, bs)); MQ(vqdmulhq_s32(as, as)); MQ(vqrdmulhq_s16(ah, ah));
    MD(vadd_s8(vget_low_s8(a), vget_high_s8(b))); MD(vpadd_s16(vget_low_s16(ah), vget_high_s16(bh)));
    MD(vqrdmulh_s16(vget_low_s16(ah), vget_low_s16(bh)));
    i64 x;
    __asm__("sqadd %d0, %d1, %d2\n" : "=w"(x) : "w"(vgetq_lane_s64(ad, 0)), "w"(vgetq_lane_s64(bd, 1))); mix(x);
    __asm__("cmhi %d0, %d1, %d2\n" : "=w"(x) : "w"(vgetq_lane_s64(ad, 0)), "w"(vgetq_lane_s64(bd, 1))); mix(x);
    i32 y;
    __asm__("sqdmulh %s0, %s1, %s2\n" : "=w"(y) : "w"(vgetq_lane_s32(as, 0)), "w"(vgetq_lane_s32(bs, 1))); mix(y);
}

__attribute__((noinline)) static void int_long(const u8 *pa, const u8 *pb, const u8 *pc) {
    int8x16_t a = vld1q_s8((const i8 *)pa), b = vld1q_s8((const i8 *)pb);
    int16x8_t ah = vreinterpretq_s16_s8(a), bh = vreinterpretq_s16_s8(b);
    int32x4_t as = vreinterpretq_s32_s8(a), bs = vreinterpretq_s32_s8(b);
    int64x2_t cd = vld1q_s64((const i64 *)pc);
    int32x4_t cs = vreinterpretq_s32_s64(cd);
    int16x8_t ch = vreinterpretq_s16_s64(cd);
    uint8x16_t au = vreinterpretq_u8_s8(a), bu = vreinterpretq_u8_s8(b);
    uint16x8_t ahu = vreinterpretq_u16_s8(a), bhu = vreinterpretq_u16_s8(b);
    MQ(vaddl_s8(vget_low_s8(a), vget_low_s8(b))); MQ(vaddl_high_u8(au, bu)); MQ(vsubl_s16(vget_low_s16(ah), vget_low_s16(bh)));
    MQ(vsubl_high_u16(ahu, bhu)); MQ(vaddw_s8(ch, vget_low_s8(a))); MQ(vaddw_high_s16(cs, ah)); MQ(vsubw_u8(vreinterpretq_u16_s16(ch), vget_high_u8(au)));
    MQ(vsubw_high_s32(cd, as));
    MD(vaddhn_s16(ah, bh)); MD(vraddhn_s32(as, bs)); MD(vsubhn_s64(cd, vreinterpretq_s64_s8(a))); MD(vrsubhn_s16(ah, ch));
    MQ(vaddhn_high_s16(vget_low_s8(b), ah, bh));
    MQ(vabdl_s8(vget_low_s8(a), vget_low_s8(b))); MQ(vabdl_high_u16(ahu, bhu)); MQ(vabal_s16(cs, vget_low_s16(ah), vget_low_s16(bh)));
    MQ(vabal_high_u8(vreinterpretq_u16_s16(ch), au, bu));
    MQ(vmull_s8(vget_low_s8(a), vget_low_s8(b))); MQ(vmull_high_u16(ahu, bhu)); MQ(vmull_s32(vget_low_s32(as), vget_low_s32(bs)));
    MQ(vmlal_s16(cs, vget_low_s16(ah), vget_low_s16(bh))); MQ(vmlal_high_u8(vreinterpretq_u16_s16(ch), au, bu));
    MQ(vmlsl_s32(cd, vget_low_s32(as), vget_low_s32(bs))); MQ(vmlsl_high_s16(cs, ah, bh));
    MQ(vqdmull_s16(vget_low_s16(ah), vget_low_s16(bh))); MQ(vqdmull_high_s32(as, bs)); MQ(vqdmull_s16(vget_low_s16(ah), vget_low_s16(ah)));
    MQ(vqdmlal_s16(cs, vget_low_s16(ah), vget_low_s16(bh))); MQ(vqdmlsl_high_s32(cd, as, bs));
}

__attribute__((noinline)) static void int_misc(const u8 *pa, const u8 *pb) {
    int8x16_t a = vld1q_s8((const i8 *)pa);
    int16x8_t ah = vreinterpretq_s16_s8(a);
    int32x4_t as = vreinterpretq_s32_s8(a);
    int64x2_t ad = vreinterpretq_s64_s8(a);
    uint8x16_t au = vreinterpretq_u8_s8(a);
    uint16x8_t ahu = vreinterpretq_u16_s8(a);
    uint32x4_t asu = vreinterpretq_u32_s8(a);
    int16x8_t bh = vld1q_s16((const i16 *)pb);
    MQ(vrev64q_s8(a)); MQ(vrev64q_s16(ah)); MQ(vrev64q_s32(as)); MQ(vrev32q_s8(a)); MQ(vrev32q_u16(ahu)); MQ(vrev16q_s8(a));
    MQ(vpaddlq_s8(a)); MQ(vpaddlq_u16(ahu)); MQ(vpaddlq_s32(as)); MQ(vpadalq_s8(bh, a)); MQ(vpadalq_u16(vreinterpretq_u32_s16(bh), ahu));
    MQ(vclsq_s8(a)); MQ(vclsq_s32(as)); MQ(vclzq_s16(ah)); MQ(vclzq_u32(asu)); MQ(vcntq_u8(au)); MQ(vmvnq_u8(au));
    MQ(vrbitq_u8(au));
    MQ(vqabsq_s8(a)); MQ(vqnegq_s16(ah)); MQ(vabsq_s32(as)); MQ(vnegq_s8(a)); MQ(vabsq_s64(ad)); MQ(vqabsq_s64(ad)); MQ(vnegq_s64(ad));
    MQ(vcgtzq_s8(a)); MQ(vcgezq_s16(ah)); MQ(vceqzq_s32(as)); MQ(vclezq_s8(a)); MQ(vcltzq_s16(ah)); MQ(vcltzq_s64(ad));
    MD(vmovn_s16(ah)); MD(vmovn_s32(as)); MD(vmovn_s64(ad)); MD(vqmovn_s16(ah)); MD(vqmovn_u32(asu)); MD(vqmovun_s16(ah));
    MD(vqmovn_s64(ad)); MQ(vmovn_high_s16(vget_low_s8(a), bh)); MQ(vqmovn_high_s32(vget_low_s16(bh), as));
    MQ(vshll_n_s8(vget_low_s8(a), 8)); MQ(vshll_high_n_u16(ahu, 16));
    i64 x;
    __asm__("abs %d0, %d1" : "=w"(x) : "w"(vgetq_lane_s64(ad, 1))); mix(x);
    i16 s;
    __asm__("sqxtn %h0, %s1" : "=w"(s) : "w"(vgetq_lane_s32(as, 2))); mix((u16)s);
}

__attribute__((noinline)) static void int_across(const u8 *pa) {
    int8x16_t a = vld1q_s8((const i8 *)pa);
    int16x8_t ah = vreinterpretq_s16_s8(a);
    int32x4_t as = vreinterpretq_s32_s8(a);
    uint8x16_t au = vreinterpretq_u8_s8(a);
    uint16x8_t ahu = vreinterpretq_u16_s8(a);
    mix((u8)vaddvq_s8(a)); mix((u16)vaddvq_s16(ah)); mix((u32)vaddvq_s32(as)); mix((u8)vaddv_s8(vget_low_s8(a)));
    mix((u8)vmaxvq_s8(a)); mix((u16)vminvq_s16(ah)); mix(vmaxvq_u8(au)); mix(vminvq_u16(ahu)); mix((u32)vmaxvq_s32(as));
    mix((u16)vaddlvq_s8(a)); mix(vaddlvq_u16(ahu)); mix((u64)vaddlvq_s32(as)); mix(vaddlv_u8(vget_low_u8(au)));
    mix((u64)vaddvq_s64(vreinterpretq_s64_s8(a)));
}

__attribute__((noinline)) static void shifts(const u8 *pa, const u8 *pb) {
    int8x16_t a = vld1q_s8((const i8 *)pa), b = vld1q_s8((const i8 *)pb);
    int16x8_t ah = vreinterpretq_s16_s8(a), bh = vreinterpretq_s16_s8(b);
    int32x4_t as = vreinterpretq_s32_s8(a), bs = vreinterpretq_s32_s8(b);
    int64x2_t ad = vreinterpretq_s64_s8(a), bd = vreinterpretq_s64_s8(b);
    uint8x16_t au = vreinterpretq_u8_s8(a), bu = vreinterpretq_u8_s8(b);
    uint16x8_t ahu = vreinterpretq_u16_s8(a);
    uint32x4_t asu = vreinterpretq_u32_s8(a);
    uint64x2_t adu = vreinterpretq_u64_s8(a);
    MQ(vshrq_n_s8(a, 3)); MQ(vshrq_n_s8(a, 8)); MQ(vshrq_n_u16(ahu, 16)); MQ(vshrq_n_u32(asu, 1)); MQ(vshrq_n_s64(ad, 64));
    MQ(vsraq_n_s16(bh, ah, 5)); MQ(vsraq_n_u8(bu, au, 8)); MQ(vrshrq_n_s32(as, 7)); MQ(vrshrq_n_u8(au, 8)); MQ(vrshrq_n_s16(ah, 16));
    MQ(vrsraq_n_u64(vreinterpretq_u64_s8(b), adu, 33)); MQ(vrsraq_n_s8(b, a, 1));
    MQ(vshlq_n_s8(a, 7)); MQ(vshlq_n_u32(asu, 31)); MQ(vsliq_n_s16(bh, ah, 4)); MQ(vsriq_n_u8(bu, au, 3)); MQ(vsriq_n_s32(bs, as, 32));
    MQ(vsliq_n_s64(bd, ad, 63));
    MQ(vqshlq_n_s8(a, 3)); MQ(vqshlq_n_u16(ahu, 9)); MQ(vqshluq_n_s32(as, 5)); MQ(vqshlq_n_s64(ad, 1));
    MD(vshrn_n_s16(ah, 3)); MD(vrshrn_n_s32(as, 16)); MD(vqshrn_n_s16(ah, 2)); MD(vqshrn_n_u32(asu, 9)); MD(vqrshrn_n_s64(ad, 31));
    MD(vqrshrn_n_u16(ahu, 1)); MD(vqshrun_n_s16(ah, 4)); MD(vqrshrun_n_s32(as, 12));
    MQ(vshrn_high_n_s16(vget_low_s8(b), ah, 5)); MQ(vqrshrun_high_n_s16(vget_low_u8(bu), bh, 3));
    MQ(vshll_n_s8(vget_low_s8(a), 3)); MQ(vshll_high_n_u8(au, 0)); MQ(vmovl_s16(vget_low_s16(ah))); MQ(vmovl_high_u32(asu));
    i64 x;
    __asm__("ushr %d0, %d1, #9" : "=w"(x) : "w"(vgetq_lane_s64(ad, 0))); mix(x);
    __asm__("srshr %d0, %d1, #64" : "=w"(x) : "w"(vgetq_lane_s64(ad, 1))); mix(x);
    u32 n;
    __asm__("fmov s2, %w1\n uqshrn b2, h2, #3\n fmov %w0, s2" : "=r"(n) : "r"((u32)vgetq_lane_u16(ahu, 3)) : "v2"); mix(n);
}

__attribute__((noinline)) static void by_elem(const u8 *pa, const u8 *pb, const u8 *pc) {
    int16x8_t ah = vld1q_s16((const i16 *)pa), bh = vld1q_s16((const i16 *)pb);
    int32x4_t as = vreinterpretq_s32_s16(ah), bs = vreinterpretq_s32_s16(bh), cs = vld1q_s32((const i32 *)pc);
    MQ(vmulq_laneq_s16(ah, bh, 5)); MQ(vmulq_laneq_s32(as, bs, 3)); MQ(vmlaq_laneq_s16(ah, bh, ah, 7)); MQ(vmlsq_laneq_s32(cs, as, bs, 1));
    MQ(vmull_laneq_s16(vget_low_s16(ah), bh, 2)); MQ(vmull_high_laneq_u32(vreinterpretq_u32_s32(as), vreinterpretq_u32_s32(bs), 0));
    MQ(vmlal_laneq_s32(vreinterpretq_s64_s32(cs), vget_low_s32(as), bs, 2)); MQ(vmlsl_high_laneq_s16(cs, ah, bh, 6));
    MQ(vqdmulhq_laneq_s16(ah, bh, 4)); MQ(vqrdmulhq_laneq_s32(as, bs, 3));
    i32 y;
    __asm__("sqrdmulh %s0, %s1, %2.s[1]" : "=w"(y) : "w"(vgetq_lane_s32(as, 0)), "w"(bs)); mix(y);
}

// Saturating doubling and rounding doubling multiply-accumulate by element. The H-size forms
// take Vm from v0-v15 (the "x" constraint).
__attribute__((noinline)) static void by_elem_sat_v(int16x8_t ah, int16x8_t bh, int32x4_t as, int32x4_t bs, int32x4_t cs) {
    int64x2_t cd = vreinterpretq_s64_s32(cs);
    MQ(vqdmull_laneq_s16(vget_low_s16(ah), bh, 3)); MQ(vqdmull_high_laneq_s16(ah, bh, 6));
    MQ(vqdmlal_laneq_s16(cs, vget_low_s16(ah), bh, 5)); MQ(vqdmlal_high_laneq_s16(cs, ah, bh, 1));
    MQ(vqdmlsl_laneq_s16(cs, vget_high_s16(ah), bh, 2)); MQ(vqdmlsl_high_laneq_s16(cs, ah, bh, 7));
    MQ(vqdmull_laneq_s32(vget_low_s32(as), bs, 2)); MQ(vqdmull_high_laneq_s32(as, bs, 1));
    MQ(vqdmlal_laneq_s32(cd, vget_low_s32(as), bs, 1)); MQ(vqdmlsl_high_laneq_s32(cd, as, bs, 3));
    int16x8_t r16 = ah;
    __asm__(".arch_extension rdma\nsqrdmlah %0.8h, %1.8h, %2.h[5]" : "+w"(r16) : "w"(ah), "x"(bh)); MQ(r16);
    r16 = bh;
    __asm__(".arch_extension rdma\nsqrdmlsh %0.4h, %1.4h, %2.h[2]" : "+w"(r16) : "w"(ah), "x"(bh)); MQ(r16);
    int32x4_t r32 = cs;
    __asm__(".arch_extension rdma\nsqrdmlah %0.4s, %1.4s, %2.s[3]" : "+w"(r32) : "w"(as), "w"(bs)); MQ(r32);
    r32 = as;
    __asm__(".arch_extension rdma\nsqrdmlsh %0.2s, %1.2s, %2.s[0]" : "+w"(r32) : "w"(as), "w"(bs)); MQ(r32);
    // Scalar forms: the low element only.
    r16 = ah;
    __asm__(".arch_extension rdma\nsqrdmlah %h0, %h1, %2.h[4]" : "+w"(r16) : "w"(ah), "x"(bh)); MQ(r16);
    r32 = cs;
    __asm__(".arch_extension rdma\nsqrdmlsh %s0, %s1, %2.s[1]" : "+w"(r32) : "w"(as), "w"(bs)); MQ(r32);
    int64x2_t r64 = cd;
    __asm__("sqdmlal %d0, %s1, %2.s[1]" : "+w"(r64) : "w"(as), "w"(bs)); MQ(r64);
    __asm__("sqdmlsl %d0, %s1, %2.s[3]" : "+w"(r64) : "w"(as), "w"(bs)); MQ(r64);
    __asm__("sqdmull %s0, %h1, %2.h[3]" : "=w"(r32) : "w"(ah), "x"(bh)); MQ(r32);
    __asm__("sqdmull %d0, %s1, %2.s[3]" : "=w"(r64) : "w"(as), "w"(bs)); MQ(r64);
    __asm__("sqdmlal %s0, %h1, %2.h[3]" : "+w"(r32) : "w"(ah), "x"(bh)); MQ(r32);
    __asm__("sqdmlsl %s0, %h1, %2.h[6]" : "+w"(r32) : "w"(ah), "x"(bh)); MQ(r32);
}

__attribute__((noinline)) static void by_elem_sat(const u8 *pa, const u8 *pb, const u8 *pc, const u8 *pd) {
    by_elem_sat_v(vld1q_s16((const i16 *)pa), vld1q_s16((const i16 *)pb), vld1q_s32((const i32 *)pc),
                  vld1q_s32((const i32 *)pd), vld1q_s32((const i32 *)pa));
    // Integer minimum times minimum: the saturating and rounding corner cases.
    int16x8_t mn = vdupq_n_s16(-32768), mx = vdupq_n_s16(32767);
    int32x4_t smn = vdupq_n_s32((i32)0x80000000), smx = vdupq_n_s32(0x7fffffff);
    by_elem_sat_v(mn, mn, smn, smn, smn);
    by_elem_sat_v(mn, mx, smn, smx, smx);
    by_elem_sat_v(mx, mx, smx, smx, smn);
    by_elem_sat_v(vsetq_lane_s16(-32768, mx, 5), mn, vsetq_lane_s32((i32)0x80000000, smx, 1), smn, vdupq_n_s32(0x40000000));
}

__attribute__((noinline)) static void moves(const u8 *pa, const u8 *pb, u64 g) {
    int8x16_t a = vld1q_s8((const i8 *)pa), b = vld1q_s8((const i8 *)pb);
    int16x8_t ah = vreinterpretq_s16_s8(a), bh = vreinterpretq_s16_s8(b);
    int32x4_t as = vreinterpretq_s32_s8(a), bs = vreinterpretq_s32_s8(b);
    int64x2_t ad = vreinterpretq_s64_s8(a), bd = vreinterpretq_s64_s8(b);
    MQ(vdupq_laneq_s8(a, 13)); MQ(vdupq_laneq_s16(ah, 6)); MQ(vdupq_laneq_s32(as, 2)); MQ(vdupq_laneq_s64(ad, 1));
    MD(vdup_laneq_s16(ah, 3)); MQ(vdupq_n_s8((i8)g)); MQ(vdupq_n_s16((i16)g)); MQ(vdupq_n_s32((i32)g)); MQ(vdupq_n_s64((i64)g));
    MQ(vsetq_lane_s8((i8)g, a, 9)); MQ(vsetq_lane_s32((i32)g, as, 3)); MQ(vcopyq_laneq_s16(ah, 1, bh, 7)); MQ(vcopyq_laneq_s64(ad, 0, bd, 1));
    mix((u8)vgetq_lane_s8(a, 15)); mix((u64)(i64)vgetq_lane_s8(a, 4)); mix((u64)(i64)vgetq_lane_s16(ah, 5));
    mix((u64)(i64)vgetq_lane_s32(as, 1)); mix((u64)vgetq_lane_s64(ad, 1)); mix(vgetq_lane_u16(vreinterpretq_u16_s8(a), 2));
    MQ(vzip1q_s8(a, b)); MQ(vzip2q_s16(ah, bh)); MQ(vuzp1q_s32(as, bs)); MQ(vuzp2q_s8(a, b)); MQ(vtrn1q_s16(ah, bh)); MQ(vtrn2q_s32(as, bs));
    MQ(vzip1q_s64(ad, bd)); MD(vzip2_s8(vget_low_s8(a), vget_low_s8(b))); MD(vuzp1_s16(vget_low_s16(ah), vget_high_s16(bh)));
    MQ(vextq_s8(a, b, 5)); MQ(vextq_s32(as, bs, 3)); MD(vext_s8(vget_low_s8(a), vget_high_s8(b), 7));
    uint8x16_t idx = vandq_u8(vreinterpretq_u8_s8(b), vdupq_n_u8(0x3f));
    uint8x16x2_t t2 = { { vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b) } };
    uint8x16x4_t t4 = { { vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b), vreinterpretq_u8_s16(vrev64q_s16(ah)), vdupq_n_u8(7) } };
    MQ(vqtbl1q_u8(vreinterpretq_u8_s8(a), idx)); MQ(vqtbl2q_u8(t2, idx)); MQ(vqtbl4q_u8(t4, vreinterpretq_u8_s8(b)));
    MQ(vqtbx1q_u8(vreinterpretq_u8_s8(b), vreinterpretq_u8_s8(a), idx)); MD(vqtbl1_u8(vreinterpretq_u8_s8(a), vget_low_u8(idx)));
    MQ(vmovq_n_u8(0xa5)); MQ(vmovq_n_u32(0x00ab0000)); MQ(vmovq_n_u16(0xff00)); MQ(vmovq_n_u64(0xff00ff0000ffff00ull));
    MQ(vmovq_n_u32(0xffff5aff)); MQ(vmovq_n_u32(0x0003ffff));
    uint32x4_t o = vreinterpretq_u32_s8(a);
    __asm__("orr %0.4s, #0x77, lsl #16" : "+w"(o)); MQ(o);
    __asm__("bic %0.8h, #0xf0" : "+w"(o)); MQ(o);
    __asm__("mvni %0.4s, #0x12, lsl #8" : "=w"(o)); MQ(o);
    __asm__("fmov %0.4s, #-1.5" : "=w"(o)); MQ(o);
    __asm__("fmov %0.2d, #0.25" : "=w"(o)); MQ(o);
}

__attribute__((noinline)) static void memory(u8 *buf, const u8 *pa) {
    uint8x16x2_t v2 = vld2q_u8(pa);
    MQ(v2.val[0]); MQ(v2.val[1]);
    uint16x8x3_t v3 = vld3q_u16((const u16 *)pa);
    MQ(v3.val[0]); MQ(v3.val[1]); MQ(v3.val[2]);
    uint32x4x4_t v4 = vld4q_u32((const u32 *)pa);
    MQ(v4.val[0]); MQ(v4.val[3]);
    uint8x8x3_t d3 = vld3_u8(pa);
    MD(d3.val[1]);
    uint32x4x3_t l3 = vld1q_u32_x3((const u32 *)pa);
    MQ(l3.val[2]);
    vst2q_u8(buf, v2); vst3q_u16((u16 *)(buf + 32), v3); vst4q_u32((u32 *)(buf + 80), v4);
    for (int i = 0; i < 144; i += 8) { u64 x; __builtin_memcpy(&x, buf + i, 8); mix(x); }
    uint16x8_t l = vld1q_lane_u16((const u16 *)(pa + 6), vreinterpretq_u16_u8(v2.val[1]), 5);
    MQ(l);
    MQ(vld1q_dup_u32((const u32 *)(pa + 12))); MD(vld1_dup_u8(pa + 3)); MQ(vld1q_dup_u64((const u64 *)(pa + 8)));
    uint8x16x2_t r2 = vld2q_dup_u8(pa + 1);
    MQ(r2.val[1]);
    uint32x4x2_t l2 = { { vreinterpretq_u32_u16(v3.val[0]), vreinterpretq_u32_u16(v3.val[2]) } };
    uint32x4x2_t ln = vld2q_lane_u32((const u32 *)(pa + 4), l2, 2);
    MQ(ln.val[0]); MQ(ln.val[1]);
    vst1q_lane_u32((u32 *)(buf + 3), vreinterpretq_u32_u8(v2.val[0]), 3);
    uint16x8x2_t s2 = { { v3.val[1], v3.val[2] } };
    vst2q_lane_u16((u16 *)(buf + 9), s2, 6);
    for (int i = 0; i < 24; i += 8) { u64 x; __builtin_memcpy(&x, buf + i, 8); mix(x); }
    // Post-indexed forms.
    const u8 *p = pa;
    uint8x16_t q0, q1;
    __asm__("ld1 {v4.16b, v5.16b}, [%2], #32\n mov %0.16b, v4.16b\n mov %1.16b, v5.16b" : "=w"(q0), "=w"(q1), "+r"(p) : : "v4", "v5");
    MQ(q0); MQ(q1); mix((u64)(p - pa));
    u64 step = 16;
    __asm__("ld1 {%0.16b}, [%1], %2" : "=w"(q0), "+r"(p) : "r"(step));
    MQ(q0); mix((u64)(p - pa));
    u8 *w = buf;
    __asm__ volatile("mov v6.16b, %1.16b\n mov v7.16b, %2.16b\n st1 {v6.16b, v7.16b}, [%0], #32" : "+r"(w) : "w"(q0), "w"(q1) : "memory", "v6", "v7");
    mix((u64)(w - buf));
    __uint128_t qv;
    __asm__("ldr %q0, [%1, #16]" : "=w"(qv) : "r"(pa)); mix((u64)qv); mix((u64)(qv >> 64));
    __asm__("ldp %q0, %q1, [%2]" : "=w"(q0), "=w"(q1) : "r"(pa)); MQ(q0); MQ(q1);
    __asm__ volatile("stp %q1, %q2, [%0, #-32]!" : "+r"(w) : "w"(q1), "w"(q0) : "memory");
    for (int i = 0; i < 32; i += 8) { u64 x; __builtin_memcpy(&x, buf + i, 8); mix(x); }
    u16 h;
    __asm__("ldr %h0, [%1, #6]" : "=w"(h) : "r"(pa)); mix(h);
}

__attribute__((noinline)) static void fp_vec(const float *pa, const float *pb, const float *pc, const double *da, const double *db) {
    float32x4_t a = vld1q_f32(pa), b = vld1q_f32(pb), c = vld1q_f32(pc);
    float64x2_t x = vld1q_f64(da), y = vld1q_f64(db);
    mixf(vaddq_f32(a, b)); mixf(vsubq_f32(a, b)); mixf(vmulq_f32(a, b)); mixf(vdivq_f32(a, b));
    mixf(vmaxq_f32(a, b)); mixf(vminq_f32(a, b)); mixf(vmaxnmq_f32(a, b)); mixf(vminnmq_f32(a, b));
    mixf(vfmaq_f32(c, a, b)); mixf(vfmsq_f32(c, a, b)); mixf(vabdq_f32(a, b)); mixf(vmulxq_f32(a, b));
    MQ(vceqq_f32(a, b)); MQ(vcgeq_f32(a, b)); MQ(vcgtq_f32(a, b)); MQ(vcageq_f32(a, b)); MQ(vcagtq_f32(a, b));
    MQ(vceqzq_f32(a)); MQ(vcltzq_f32(a)); MQ(vclezq_f32(b)); MQ(vcgezq_f32(b)); MQ(vcgtzq_f32(c));
    mixf(vpaddq_f32(a, b)); mixf(vpmaxq_f32(a, b)); mixf(vpminnmq_f32(a, b));
    mixf(vrecpeq_f32(a)); mixf(vrsqrteq_f32(a)); mixf(vrecpsq_f32(a, b)); mixf(vrsqrtsq_f32(a, b));
    mixf(vrndq_f32(a)); mixf(vrndmq_f32(a)); mixf(vrndpq_f32(a)); mixf(vrndaq_f32(a)); mixf(vrndnq_f32(a)); mixf(vrndiq_f32(a)); mixf(vrndxq_f32(a));
    mixf(vsqrtq_f32(a)); mixf(vabsq_f32(a)); mixf(vnegq_f32(a));
    MQ(vcvtq_s32_f32(a)); MQ(vcvtq_u32_f32(a)); MQ(vcvtnq_s32_f32(a)); MQ(vcvtmq_u32_f32(a)); MQ(vcvtpq_s32_f32(a)); MQ(vcvtaq_s32_f32(a));
    mixf(vcvtq_f32_s32(vreinterpretq_s32_f32(b))); mixf(vcvtq_f32_u32(vreinterpretq_u32_f32(c)));
    MQ(vcvtq_n_s32_f32(a, 10)); MQ(vcvtq_n_u32_f32(b, 32)); mixf(vcvtq_n_f32_s32(vreinterpretq_s32_f32(c), 7)); mixf(vcvtq_n_f32_u32(vreinterpretq_u32_f32(a), 32));
    mixdbl(vcvt_f64_f32(vget_low_f32(a))); mixdbl(vcvt_high_f64_f32(b)); mixf(vcvt_high_f32_f64(vget_low_f32(c), x));
    float16x4_t h = vcvt_f16_f32(a);
    MD(vreinterpret_u8_f16(h)); mixf(vcvt_f32_f16(h));
    mixdbl(vaddq_f64(x, y)); mixdbl(vmulq_f64(x, y)); mixdbl(vdivq_f64(x, y)); mixdbl(vfmaq_f64(y, x, x)); mixdbl(vminnmq_f64(x, y));
    mixdbl(vmaxq_f64(x, y)); mixdbl(vsqrtq_f64(x)); mixdbl(vrndmq_f64(x)); mixdbl(vrecpeq_f64(x)); mixdbl(vrsqrteq_f64(y));
    MQ(vcvtq_s64_f64(x)); MQ(vcvtnq_u64_f64(y)); mixdbl(vcvtq_f64_s64(vreinterpretq_s64_f64(y))); MQ(vcgtq_f64(x, y));
    mixdbl(vpaddq_f64(x, y)); mixdbl(vabdq_f64(x, y)); mixdbl(vpminq_f64(x, y)); mixdbl(vpmaxq_f64(x, y));
    mixf(vmulq_laneq_f32(a, b, 3)); mixf(vfmaq_laneq_f32(c, a, b, 1)); mixf(vfmsq_laneq_f32(c, a, b, 2)); mixf(vmulxq_laneq_f32(a, b, 0));
    mixdbl(vmulq_laneq_f64(x, y, 1)); mixdbl(vfmaq_laneq_f64(y, x, y, 0));
    float r;
    r = vmaxvq_f32(a); mixf(vdupq_n_f32(r)); r = vminvq_f32(b); mixf(vdupq_n_f32(r));
    r = vmaxnmvq_f32(a); mixf(vdupq_n_f32(r)); r = vminnmvq_f32(c); mixf(vdupq_n_f32(r));
    r = vpadds_f32(vget_low_f32(a)); mixf(vdupq_n_f32(r));
    mixdbl(vdupq_n_f64(vpaddd_f64(x))); mixdbl(vdupq_n_f64(vpmaxnmqd_f64(y)));
    float s;
    __asm__("fmul %s0, %s1, %2.s[3]" : "=w"(s) : "w"(vgetq_lane_f32(a, 0)), "w"(b)); mixf(vdupq_n_f32(s));
    __asm__("frecps %s0, %s1, %s2" : "=w"(s) : "w"(vgetq_lane_f32(a, 1)), "w"(vgetq_lane_f32(b, 1))); mixf(vdupq_n_f32(s));
    __asm__("fcmge %s0, %s1, %s2" : "=w"(s) : "w"(vgetq_lane_f32(a, 2)), "w"(vgetq_lane_f32(b, 2))); mixf(vdupq_n_f32(s));
    u32 cv;
    __asm__("fcvtzs %s0, %s1" : "=w"(cv) : "w"(vgetq_lane_f32(a, 3))); mix(cv);
    __asm__("scvtf %s0, %s1, #3" : "=w"(s) : "w"(cv)); mixf(vdupq_n_f32(s));
}

static u64 rng = 0x243f6a8885a308d3ull;
static u8 rnd8(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (u8)(rng >> 56);
}

static const u32 fspecial[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7fa00000,
    0x00000001, 0x7f7fffff, 0x4f000000, 0xcf000001, 0x3f000000, 0x40400000, 0x4b000001, 0x3e800000,
};

int main(void) {
    u8 buf[160] __attribute__((aligned(16)));
    for (int round = 0; round < 24; round++) {
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 64; j++) in[i][j] = rnd8();
        // Some lanes at the integer edges.
        if (round % 3 == 0) {
            for (int j = 0; j < 64; j += 4) in[round % 8][j] = 0x80, in[(round + 1) % 8][j + 1] = 0x7f;
            for (int j = 0; j < 16; j++) in[2][j] = (u8)(j * 9 - 70);
        }
        int_same(in[0], in[1], in[2]);
        int_long(in[3], in[4], in[5]);
        int_misc(in[6], in[7]);
        int_across(in[round % 8]);
        shifts(in[1], in[2]);
        by_elem(in[4], in[5], in[6]);
        by_elem_sat(in[4], in[5], in[6], in[7]);
        moves(in[0], in[7], opaque(rng));
        memory(buf, in[3]);
    }
    report("integer");
    float fa[4], fb[4], fc[4];
    double da[2], db[2];
    for (int round = 0; round < 64; round++) {
        for (int i = 0; i < 4; i++) {
            u32 x = (u32)rnd8() << 24 | (u32)rnd8() << 16 | (u32)rnd8() << 8 | rnd8();
            // Keep most values in a useful range, with specials mixed in.
            u32 ua = (x & 0x807fffff) | (u32)(100 + rnd8() % 56) << 23;
            u32 ub = round % 4 == 0 ? fspecial[(round / 4 + i) % 16] : (x ^ 0x5a5a5a5a) & 0xbfffffff;
            u32 uc = fspecial[(round + i * 5) % 16] ^ (rnd8() & 1 ? 0 : x & 0x3fffff);
            __builtin_memcpy(&fa[i], &ua, 4), __builtin_memcpy(&fb[i], &ub, 4), __builtin_memcpy(&fc[i], &uc, 4);
        }
        for (int i = 0; i < 2; i++) {
            u64 x = 0;
            for (int k = 0; k < 8; k++) x = x << 8 | rnd8();
            u64 ua = (x & 0x800fffffffffffffull) | (u64)(900 + rnd8() % 240) << 52;
            u64 ub = round % 5 == 0 ? (u64)fspecial[round % 16] << 32 : x >> 2;
            __builtin_memcpy(&da[i], &ua, 8), __builtin_memcpy(&db[i], &ub, 8);
        }
        fp_vec(fa, fb, fc, da, db);
    }
    report("float");
    return (int)(checksum & 0x7f);
}
