// Source platform pack "switch1": the video engines behind nvhost-nvdec and nvhost-vic.
// A submission's command buffers are host1x command streams; the ones pushed to the decoder (NVDEC)
// and the compositor (VIC) are run here when they are submitted:
//   - NVDEC, VP9: the registers name the frame's picture info, the bitstream and the surfaces. The
//     engine decodes a bare frame, so the headers the codec needs are written again from the
//     picture info and the probability tables (as Eden does), and libavcodec decodes the result.
//     Decoded frames wait in a queue.
//   - VIC: takes the next decoded frame, converts it to the output surface's format (pitch or
//     block linear RGBA) and writes it to memory, where the game samples it as a texture.
// libavcodec is loaded when the first frame is decoded; without it (or its headers when this file
// is built) the movies stay blank.
// Ported from Eden (src/video_core/host1x/: nvdec.cpp, vic.cpp, ffmpeg.cpp, cdma_pusher.cpp,
// codecs/vp9.cpp, codecs/decoder.cpp, codec_types.h; GPL-2.0-or-later, see THIRD_PARTY.md).
#define _GNU_SOURCE
#include "horizon.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if __has_include(<libavcodec/avcodec.h>)
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/log.h>
#define HAVE_FFMPEG 1
#endif

// srv_nvdrv.c: the host address of video engine memory (len bytes at iova), NULL if it is not mapped.
uint8_t *nvdrv_iova(uint64_t iova, uint64_t len);
void video_run(int chan, int vic, const uint32_t *w, uint32_t n);

static int trace_video(void) {
    static int t = -1;
    if (t < 0) t = getenv("THESEUS_TRACE_VIDEO") != NULL;
    return t;
}

static uint64_t bits(uint64_t v, unsigned lo, unsigned n) { return (v >> lo) & (n >= 64 ? ~0ull : (1ull << n) - 1); }

// ---- growable byte vector ----------------------------------------------------------------------

typedef struct {
    uint8_t *p;
    size_t len, cap;
} Vec;

static void vec_put(Vec *v, uint8_t b) {
    if (v->len == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 256;
        v->p = realloc(v->p, v->cap);
        if (!v->p) rt_fatal("switch1: video: out of memory");
    }
    v->p[v->len++] = b;
}

// ---- the headers' writers ----------------------------------------------------------------------
// VpxRangeEncoder and VpxBitStreamWriter of Eden's vp9.cpp.

typedef struct {
    Vec out;
    uint32_t low, range;
    int32_t count;
} RangeEnc;

static void enc_bit(RangeEnc *e, int bit, int probability) {
    uint32_t range = e->range;
    uint32_t split = 1 + (((range - 1) * (uint32_t)probability) >> 8);
    uint32_t local = split;
    if (bit) {
        e->low += split;
        local = range - split;
    }
    int32_t shift = local == 0 ? 0 : __builtin_clz(local) - 24;
    local <<= shift;
    e->count += shift;
    if (e->count >= 0) {
        int32_t offset = shift - e->count;
        if (((e->low << (offset - 1)) >> 31) != 0) { // carry into the bytes written
            size_t i = e->out.len - 1;
            while (e->out.p[i] == 0xff) e->out.p[i--] = 0;
            e->out.p[i]++;
        }
        vec_put(&e->out, (uint8_t)(e->low >> (24 - offset)));
        e->low <<= offset;
        shift = e->count;
        e->low &= 0xffffff;
        e->count -= 8;
    }
    e->low <<= shift;
    e->range = local;
}

static void enc_half(RangeEnc *e, int bit) { enc_bit(e, bit, 128); }

static void enc_bits(RangeEnc *e, int32_t value, int32_t size) {
    for (int32_t b = size - 1; b >= 0; b--) enc_half(e, (value >> b) & 1);
}

static void enc_init(RangeEnc *e) {
    *e = (RangeEnc){.range = 0xff, .count = -24};
    enc_half(e, 0);
}

static void enc_end(RangeEnc *e) {
    for (int i = 0; i < 32; i++) enc_half(e, 0);
}

typedef struct {
    Vec out;
    int32_t buffer, pos;
} BitWriter;

static void bw_flush(BitWriter *w) {
    if (w->pos == 0) return;
    vec_put(&w->out, (uint8_t)w->buffer);
    w->buffer = w->pos = 0;
}

static void bw_bits(BitWriter *w, uint32_t value, uint32_t count) {
    int32_t done = 0, remaining = (int32_t)count;
    while (remaining > 0) {
        if (w->pos == 8) bw_flush(w);
        int32_t copy = remaining, free_bits = 8 - w->pos;
        if (copy > free_bits) copy = free_bits;
        int32_t mask = (1 << copy) - 1;
        int32_t src = ((int32_t)count - done) - copy;
        int32_t dst = (8 - w->pos) - copy;
        w->buffer |= (int32_t)((value >> src) & (uint32_t)mask) << dst;
        done += copy;
        w->pos += copy;
        remaining -= copy;
    }
}

static void bw_u(BitWriter *w, uint32_t v, uint32_t n) { bw_bits(w, v, n); }
static void bw_bit(BitWriter *w, int b) { bw_bits(w, b ? 1 : 0, 1); }
static void bw_s(BitWriter *w, int32_t v, uint32_t n) {
    int sign = v < 0;
    if (sign) v = -v;
    bw_bits(w, ((uint32_t)v << 1) | (sign ? 1 : 0), n + 1);
}
static void bw_delta_q(BitWriter *w, uint32_t v) {
    bw_bit(w, v != 0);
    if (v) bw_bits(w, v, 4);
}

// ---- VP9 structures (codec_types.h) -----------------------------------------------------------------

typedef struct {
    int16_t width, height, luma_pitch, chroma_pitch;
} FrameDims;

typedef struct {
    uint8_t enabled, update_map, temporal_update, abs_delta;
    uint8_t feature_enabled[8][4];
    int16_t feature_data[8][4];
} Segmentation;
_Static_assert(sizeof(Segmentation) == 0x64, "Segmentation");

// The game-side probability tables once converted (what the compressed header carries).
typedef struct {
    uint8_t y_mode_prob[36], partition_prob[64], coef_probs[1728], switchable_interp_prob[8], inter_mode_prob[28],
        intra_inter_prob[4], comp_inter_prob[5], single_ref_prob[10], comp_ref_prob[5], tx_32x32_prob[6],
        tx_16x16_prob[4], tx_8x8_prob[2], skip_probs[3], joints[3], sign[2], classes[20], class_0[2], prob_bits[20],
        class_0_fr[12], fr[6], class_0_hp[2], high_precision[2];
} Vp9Probs;
_Static_assert(sizeof(Vp9Probs) == 0x7B4, "Vp9Probs");

typedef struct {
    uint32_t bitstream_size;
    uint64_t frame_offsets[4];
    int8_t ref_frame_sign_bias[4];
    int32_t base_q_index, y_dc_delta_q, uv_dc_delta_q, uv_ac_delta_q, transform_mode, interp_filter, reference_mode,
        log2_tile_cols, log2_tile_rows;
    int8_t ref_deltas[4], mode_deltas[2];
    Vp9Probs entropy;
    FrameDims frame_size;
    uint8_t first_level, sharpness_level;
    uint8_t is_key_frame, intra_only, last_frame_was_key, error_resilient_mode, last_frame_shown, show_frame, lossless,
        allow_high_precision_mv, segment_enabled, mode_ref_delta_enabled;
    Segmentation segmentation;
    uint8_t seg_tree_probs[7], seg_pred_probs[3];
} Vp9Info;

// What the engine reads: the picture info (0x100 bytes) and the probability table.
typedef struct __attribute__((packed)) {
    uint8_t pad0[0x30];
    uint32_t bitstream_size;
    uint8_t pad1[0x48 - 0x34];
    FrameDims last, golden, alt, current;
    uint32_t flags;
    int8_t ref_frame_sign_bias[4];
    uint8_t first_level, sharpness_level, base_q_index, y_dc_delta_q, uv_ac_delta_q, uv_dc_delta_q, lossless, tx_mode,
        allow_high_precision_mv, interp_filter, reference_mode;
    uint8_t pad2[3];
    uint8_t log2_tile_cols, log2_tile_rows;
    Segmentation segmentation;
    struct {
        uint8_t mode_ref_delta_enabled;
        int8_t ref_deltas[4], mode_deltas[2];
    } loop_filter;
    uint8_t pad3[21];
} PictureInfo;
_Static_assert(sizeof(PictureInfo) == 0x100, "PictureInfo");
_Static_assert(offsetof(PictureInfo, segmentation) == 0x80, "PictureInfo segmentation");

enum { F_KEY = 1, F_LAST_KEY = 2, F_SIZE_CHANGED = 4, F_ERROR_RESILIENT = 8, F_LAST_SHOWN = 16, F_INTRA_ONLY = 32 };

typedef struct __attribute__((packed)) {
    uint8_t kf_bmode_prob[800], kf_bmode_probB[100], ref_pred_probs[3], mb_segment_tree_probs[7], segment_pred_probs[3],
        ref_scores[4], prob_comppred[2], pad0[9], kf_uv_mode_prob[80], kf_uv_mode_probB[10], pad1[6], inter_mode_prob[28],
        intra_inter_prob[4], pad2[80], tx_8x8_prob[2], tx_16x16_prob[4], tx_32x32_prob[6], y_mode_prob_e8[4],
        y_mode_prob_e0e7[4][8], pad3[64], partition_prob[64], pad4[10], switchable_interp_prob[8], comp_inter_prob[5],
        skip_probs[3], pad5[1], joints[3], sign[2], class_0[2], fr[6], class_0_hp[2], high_precision[2], classes[20],
        class_0_fr[12], pred_bits[20], single_ref_prob[10], comp_ref_prob[5], pad6[17], coef_probs[2304];
} EntropyProbs;
_Static_assert(offsetof(EntropyProbs, coef_probs) == 0x5A0, "EntropyProbs coef_probs");
_Static_assert(offsetof(EntropyProbs, comp_ref_prob) == 0x58A, "EntropyProbs comp_ref_prob");

static void entropy_convert(const EntropyProbs *e, Vp9Probs *fc) {
    memcpy(fc->inter_mode_prob, e->inter_mode_prob, 28);
    memcpy(fc->intra_inter_prob, e->intra_inter_prob, 4);
    memcpy(fc->tx_8x8_prob, e->tx_8x8_prob, 2);
    memcpy(fc->tx_16x16_prob, e->tx_16x16_prob, 4);
    memcpy(fc->tx_32x32_prob, e->tx_32x32_prob, 6);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 9; j++) fc->y_mode_prob[j + 9 * i] = j < 8 ? e->y_mode_prob_e0e7[i][j] : e->y_mode_prob_e8[i];
    memcpy(fc->partition_prob, e->partition_prob, 64);
    memcpy(fc->switchable_interp_prob, e->switchable_interp_prob, 8);
    memcpy(fc->comp_inter_prob, e->comp_inter_prob, 5);
    memcpy(fc->skip_probs, e->skip_probs, 3);
    memcpy(fc->joints, e->joints, 3);
    memcpy(fc->sign, e->sign, 2);
    memcpy(fc->class_0, e->class_0, 2);
    memcpy(fc->fr, e->fr, 6);
    memcpy(fc->class_0_hp, e->class_0_hp, 2);
    memcpy(fc->high_precision, e->high_precision, 2);
    memcpy(fc->classes, e->classes, 20);
    memcpy(fc->class_0_fr, e->class_0_fr, 12);
    memcpy(fc->prob_bits, e->pred_bits, 20);
    memcpy(fc->single_ref_prob, e->single_ref_prob, 10);
    memcpy(fc->comp_ref_prob, e->comp_ref_prob, 5);
    for (size_t i = 0; i < sizeof e->coef_probs; i += 4) { // the fourth of each four is unused
        size_t j = i - i / 4;
        fc->coef_probs[j] = e->coef_probs[i];
        fc->coef_probs[j + 1] = e->coef_probs[i + 1];
        fc->coef_probs[j + 2] = e->coef_probs[i + 2];
    }
}

static const Vp9Probs default_probs =
#include "video_probs.h"
    ;

// ---- the compressed header ----------------------------------------------------------------------------

static int32_t recenter_nonneg(int32_t n, int32_t o) {
    if (n > o * 2) return n;
    if (n >= o) return (n - o) * 2;
    return (o - n) * 2 - 1;
}

static int32_t remap_probability(int32_t n, int32_t o) {
    n--;
    o--;
    int32_t m = o * 2 <= 0xff ? recenter_nonneg(n, o) - 1 : recenter_nonneg(0xff - 1 - n, 0xff - 1 - o) - 1;
    uint8_t i = (uint8_t)(m > 0 ? m : 0);
    return (i + 7) % 13 == 0 ? (i + 7) / 13 - 1 : i + 20 - (i + 7) / 13;
}

static int write_less_than(RangeEnc *e, int32_t value, int32_t test) {
    int lt = value < test;
    enc_half(e, !lt);
    return lt;
}

static void encode_term_subexp(RangeEnc *e, int32_t value) {
    if (write_less_than(e, value, 16)) {
        enc_bits(e, value, 4);
    } else if (write_less_than(e, value, 32)) {
        enc_bits(e, value - 16, 4);
    } else if (write_less_than(e, value, 64)) {
        enc_bits(e, value - 32, 5);
    } else {
        value -= 64;
        const int32_t size = 8, mask = (1 << size) - 191, delta = value - mask;
        if (delta < 0) {
            enc_bits(e, value, size - 1);
        } else {
            enc_bits(e, delta / 2 + mask, size - 1);
            enc_bits(e, delta & 1, 1);
        }
    }
}

static void write_prob_update(RangeEnc *e, uint8_t n, uint8_t o) {
    int update = n != o;
    enc_bit(e, update, 252);
    if (update) encode_term_subexp(e, remap_probability(n, o));
}

static void write_probs(RangeEnc *e, const uint8_t *n, const uint8_t *o, size_t count) {
    for (size_t i = 0; i < count; i++) write_prob_update(e, n[i], o[i]);
}

static void write_probs_aligned4(RangeEnc *e, const uint8_t *n, const uint8_t *o, size_t count) {
    for (size_t i = 0; i < count; i += 4) write_probs(e, n + i, o + i, 3);
}

static void write_mv_prob_update(RangeEnc *e, uint8_t n, uint8_t o) {
    int update = n != o;
    enc_bit(e, update, 252);
    if (update) enc_bits(e, n >> 1, 7);
}

static void write_mv_probs(RangeEnc *e, const uint8_t *n, const uint8_t *o, size_t count) {
    for (size_t i = 0; i < count; i++) write_mv_prob_update(e, n[i], o[i]);
}

static void write_coef_probs(RangeEnc *e, int32_t tx_mode, const uint8_t *n, const uint8_t *o) {
    const uint32_t block_bytes = 2 * 2 * 6 * 6 * 3;
    for (uint32_t block = 0; block < 4; block++) {
        uint32_t base = block * block_bytes;
        int update = memcmp(n + base, o + base, block_bytes) != 0;
        enc_half(e, update);
        if (update) {
            uint32_t index = base;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 6; k++)
                        for (int l = 0; l < 6; l++) {
                            if (k != 0 || l < 3) write_probs(e, n + index, o + index, 3);
                            index += 3;
                        }
        }
        if (block == (uint32_t)tx_mode) break;
    }
}

// ---- the VP9 decoder state ------------------------------------------------------------------------------

typedef struct {
    Vp9Info info;
    Vec bits;
} Vp9Frame;

typedef struct {
    int8_t loop_filter_ref_deltas[4], loop_filter_mode_deltas[2];
    Vp9Frame next;
    Vp9Probs frame_ctxs[4];
    int swap_ref_indices;
    Segmentation last_segmentation;
    Vp9Info cur;
    Vp9Probs prev;
    Vec scratch;
} Vp9;

static int32_t min_log2_tile_cols(int32_t width) {
    int32_t sb64 = (width + 63) / 64, m = 0;
    while ((64 << m) < sb64) m++;
    return m;
}

static int32_t max_log2_tile_cols(int32_t width) {
    int32_t sb64 = (width + 63) / 64, m = 1;
    while ((sb64 >> m) >= 4) m++;
    return m - 1;
}

static void write_segmentation(Vp9 *v, BitWriter *w) {
    const Vp9Info *c = &v->cur;
    int enabled = c->segmentation.enabled != 0;
    bw_bit(w, enabled);
    if (!enabled) return;
    int update_map = c->segmentation.update_map != 0;
    bw_bit(w, update_map);
    if (update_map) {
        for (int i = 0; i < 7; i++) {
            int coded = c->seg_tree_probs[i] != 255;
            bw_bit(w, coded);
            if (coded) bw_u(w, c->seg_tree_probs[i], 8);
        }
        int temporal = c->segmentation.temporal_update != 0;
        bw_bit(w, temporal);
        if (temporal)
            for (int i = 0; i < 3; i++) {
                int coded = c->seg_pred_probs[i] != 255;
                bw_bit(w, coded);
                if (coded) bw_u(w, c->seg_pred_probs[i], 8);
            }
    }
    if (memcmp(&v->last_segmentation, &c->segmentation, sizeof(Segmentation)) == 0) {
        bw_bit(w, 0);
        return;
    }
    v->last_segmentation = c->segmentation;
    bw_bit(w, 1);
    bw_bit(w, c->segmentation.abs_delta != 0);
    static const int feature_bits[4] = {8, 6, 2, 0};
    for (int i = 0; i < 8; i++) {
        for (int f = 0; f < 3; f++) {
            int on = c->segmentation.feature_enabled[i][f] != 0;
            bw_bit(w, on);
            if (!on) continue;
            if (f < 2)
                bw_s(w, c->segmentation.feature_data[i][f], feature_bits[f]);
            else
                bw_u(w, (uint32_t)c->segmentation.feature_data[i][f], feature_bits[f]);
        }
        bw_bit(w, c->segmentation.feature_enabled[i][3] != 0);
    }
}

static void compose_compressed_header(Vp9 *v, Vec *out) {
    Vp9Info *c = &v->cur;
    Vp9Probs *prev = &v->prev;
    const Vp9Probs *n = &c->entropy;
    RangeEnc e;
    enc_init(&e);
    int update_probs = !c->is_key_frame && c->show_frame;
    if (!c->lossless) {
        if (c->transform_mode >= 3) {
            enc_bits(&e, 3, 2);
            enc_half(&e, c->transform_mode == 4);
        } else {
            enc_bits(&e, c->transform_mode, 2);
        }
    }
    if (c->transform_mode == 4) {
        write_probs(&e, n->tx_8x8_prob, prev->tx_8x8_prob, 2);
        write_probs(&e, n->tx_16x16_prob, prev->tx_16x16_prob, 4);
        write_probs(&e, n->tx_32x32_prob, prev->tx_32x32_prob, 6);
        if (update_probs) {
            memcpy(prev->tx_8x8_prob, n->tx_8x8_prob, 2);
            memcpy(prev->tx_16x16_prob, n->tx_16x16_prob, 4);
            memcpy(prev->tx_32x32_prob, n->tx_32x32_prob, 6);
        }
    }
    write_coef_probs(&e, c->transform_mode, n->coef_probs, prev->coef_probs);
    write_probs(&e, n->skip_probs, prev->skip_probs, 3);
    if (update_probs) {
        memcpy(prev->coef_probs, n->coef_probs, sizeof n->coef_probs);
        memcpy(prev->skip_probs, n->skip_probs, 3);
    }
    if (!c->intra_only) {
        write_probs_aligned4(&e, n->inter_mode_prob, prev->inter_mode_prob, 28);
        if (c->interp_filter == 4) {
            write_probs(&e, n->switchable_interp_prob, prev->switchable_interp_prob, 8);
            if (update_probs) memcpy(prev->switchable_interp_prob, n->switchable_interp_prob, 8);
        }
        write_probs(&e, n->intra_inter_prob, prev->intra_inter_prob, 4);
        if ((c->ref_frame_sign_bias[1] & 1) != (c->ref_frame_sign_bias[2] & 1) ||
            (c->ref_frame_sign_bias[1] & 1) != (c->ref_frame_sign_bias[3] & 1)) {
            if (c->reference_mode >= 1) {
                enc_bits(&e, 1, 1);
                enc_half(&e, c->reference_mode == 2);
            } else {
                enc_bits(&e, 0, 1);
            }
        }
        if (c->reference_mode == 2) {
            write_probs(&e, n->comp_inter_prob, prev->comp_inter_prob, 5);
            if (update_probs) memcpy(prev->comp_inter_prob, n->comp_inter_prob, 5);
        }
        if (c->reference_mode != 1) {
            write_probs(&e, n->single_ref_prob, prev->single_ref_prob, 10);
            if (update_probs) memcpy(prev->single_ref_prob, n->single_ref_prob, 10);
        }
        if (c->reference_mode != 0) {
            write_probs(&e, n->comp_ref_prob, prev->comp_ref_prob, 5);
            if (update_probs) memcpy(prev->comp_ref_prob, n->comp_ref_prob, 5);
        }
        write_probs(&e, n->y_mode_prob, prev->y_mode_prob, 36);
        write_probs_aligned4(&e, n->partition_prob, prev->partition_prob, 64);
        write_mv_probs(&e, n->joints, prev->joints, 3);
        if (update_probs) {
            memcpy(prev->inter_mode_prob, n->inter_mode_prob, 28);
            memcpy(prev->intra_inter_prob, n->intra_inter_prob, 4);
            memcpy(prev->y_mode_prob, n->y_mode_prob, 36);
            memcpy(prev->partition_prob, n->partition_prob, 64);
            memcpy(prev->joints, n->joints, 3);
        }
        for (int i = 0; i < 2; i++) {
            write_mv_prob_update(&e, n->sign[i], prev->sign[i]);
            write_mv_probs(&e, n->classes + i * 10, prev->classes + i * 10, 10);
            write_mv_prob_update(&e, n->class_0[i], prev->class_0[i]);
            write_mv_probs(&e, n->prob_bits + i * 10, prev->prob_bits + i * 10, 10);
        }
        for (int i = 0; i < 2; i++) {
            write_mv_probs(&e, n->class_0_fr + i * 6, prev->class_0_fr + i * 6, 6);
            write_mv_probs(&e, n->fr + i * 3, prev->fr + i * 3, 3);
        }
        if (c->allow_high_precision_mv)
            for (int i = 0; i < 2; i++) {
                write_mv_prob_update(&e, n->class_0_hp[i], prev->class_0_hp[i]);
                write_mv_prob_update(&e, n->high_precision[i], prev->high_precision[i]);
            }
        if (update_probs) {
            memcpy(prev->sign, n->sign, 2);
            memcpy(prev->classes, n->classes, 20);
            memcpy(prev->class_0, n->class_0, 2);
            memcpy(prev->prob_bits, n->prob_bits, 20);
            memcpy(prev->class_0_fr, n->class_0_fr, 12);
            memcpy(prev->fr, n->fr, 6);
            memcpy(prev->class_0_hp, n->class_0_hp, 2);
            memcpy(prev->high_precision, n->high_precision, 2);
        }
    }
    enc_end(&e);
    *out = e.out;
}

static void compose_uncompressed_header(Vp9 *v, BitWriter *w) {
    Vp9Info *c = &v->cur;
    bw_u(w, 2, 2);                       // frame marker
    bw_u(w, 0, 2);                       // profile
    bw_bit(w, 0);                        // show existing frame
    bw_bit(w, !c->is_key_frame);         // is not a key frame
    bw_bit(w, c->show_frame);
    bw_bit(w, c->error_resilient_mode);
    if (c->is_key_frame) {
        bw_u(w, 0x498342, 24);           // sync code
        bw_u(w, 0, 3);                   // color space
        bw_u(w, 0, 1);                   // color range
        bw_u(w, (uint32_t)(c->frame_size.width - 1), 16);
        bw_u(w, (uint32_t)(c->frame_size.height - 1), 16);
        bw_bit(w, 0);                    // render size differs
        v->prev = default_probs;
        v->swap_ref_indices = 0;
        memset(v->loop_filter_ref_deltas, 0, sizeof v->loop_filter_ref_deltas);
        memset(v->loop_filter_mode_deltas, 0, sizeof v->loop_filter_mode_deltas);
        for (int i = 0; i < 4; i++) v->frame_ctxs[i] = default_probs;
        c->intra_only = 1;
    } else {
        if (!c->show_frame)
            bw_bit(w, c->intra_only);
        else
            c->intra_only = 0;
        if (!c->error_resilient_mode) bw_u(w, 0, 2); // reset frame context
        const uint64_t *cur = c->frame_offsets, *next = v->next.info.frame_offsets;
        int ref_frames_different = cur[1] != cur[2];
        int next_references_swap = next[1] == cur[2] || next[2] == cur[1];
        int needs_ref_swap = ref_frames_different && next_references_swap;
        if (needs_ref_swap) v->swap_ref_indices = !v->swap_ref_indices;
        uint32_t refresh = 0;
        for (uint32_t i = 0; i < 3; i++)
            if (cur[3] == next[i]) refresh |= 1u << i;
        if (v->swap_ref_indices) { // golden (bits 1-2) and alt (bit 3) trade places, as Eden's bit fields do
            uint32_t golden = (refresh >> 1) & 3, alt = (refresh >> 2) & 1;
            refresh = (refresh & ~0xeu) | (alt << 1) | (golden << 2 & 0xc);
        }
        if (c->intra_only) {
            bw_u(w, 0x498342, 24);
            bw_u(w, refresh, 8);
            bw_u(w, (uint32_t)(c->frame_size.width - 1), 16);
            bw_u(w, (uint32_t)(c->frame_size.height - 1), 16);
            bw_bit(w, 0);
        } else {
            int swap_indices = needs_ref_swap ^ v->swap_ref_indices;
            static const int straight[3] = {0, 1, 2}, swapped[3] = {0, 2, 1};
            const int *ref_index = swap_indices ? swapped : straight;
            bw_u(w, refresh, 8);
            for (int i = 1; i < 4; i++) {
                bw_u(w, (uint32_t)ref_index[i - 1], 3);
                bw_u(w, (uint32_t)c->ref_frame_sign_bias[i] & 1, 1);
            }
            bw_bit(w, 1); // frame size with refs
            bw_bit(w, 0); // render size differs
            bw_bit(w, c->allow_high_precision_mv);
            bw_bit(w, c->interp_filter == 4);
            if (c->interp_filter != 4) bw_u(w, (uint32_t)c->interp_filter, 2);
        }
    }
    if (!c->error_resilient_mode) {
        bw_bit(w, 1); // refresh frame context
        bw_bit(w, 1); // frame parallel decoding
    }
    int ctx = c->show_frame ? 0 : 1;
    bw_u(w, (uint32_t)ctx, 2);
    v->prev = v->frame_ctxs[ctx];
    v->frame_ctxs[ctx] = c->entropy;
    bw_u(w, c->first_level, 6);
    bw_u(w, c->sharpness_level, 3);
    bw_bit(w, c->mode_ref_delta_enabled);
    if (c->mode_ref_delta_enabled) {
        int upd_ref[4], upd_mode[2], any = 0;
        for (int i = 0; i < 4; i++) any |= upd_ref[i] = v->loop_filter_ref_deltas[i] != c->ref_deltas[i];
        for (int i = 0; i < 2; i++) any |= upd_mode[i] = v->loop_filter_mode_deltas[i] != c->mode_deltas[i];
        bw_bit(w, any);
        if (any) {
            for (int i = 0; i < 4; i++) {
                bw_bit(w, upd_ref[i]);
                if (upd_ref[i]) bw_s(w, c->ref_deltas[i], 6);
            }
            for (int i = 0; i < 2; i++) {
                bw_bit(w, upd_mode[i]);
                if (upd_mode[i]) bw_s(w, c->mode_deltas[i], 6);
            }
            memcpy(v->loop_filter_ref_deltas, c->ref_deltas, 4);
            memcpy(v->loop_filter_mode_deltas, c->mode_deltas, 2);
        }
    }
    bw_u(w, (uint32_t)c->base_q_index, 8);
    bw_delta_q(w, (uint32_t)c->y_dc_delta_q);
    bw_delta_q(w, (uint32_t)c->uv_dc_delta_q);
    bw_delta_q(w, (uint32_t)c->uv_ac_delta_q);
    write_segmentation(v, w);
    int32_t min_cols = min_log2_tile_cols(c->frame_size.width), max_cols = max_log2_tile_cols(c->frame_size.width);
    int32_t diff = c->log2_tile_cols - min_cols, inc_mask = (1 << diff) - 1;
    if (c->log2_tile_cols < max_cols)
        bw_u(w, (uint32_t)inc_mask << 1, (uint32_t)diff + 1);
    else
        bw_u(w, (uint32_t)inc_mask, (uint32_t)diff);
    int rows_nonzero = c->log2_tile_rows != 0;
    bw_bit(w, rows_nonzero);
    if (rows_nonzero) bw_bit(w, c->log2_tile_rows > 1);
}

// ---- the NVDEC engine -------------------------------------------------------------------------------------

enum {
    NV_SET_CODEC = 0x80,
    NV_EXECUTE = 0xc0,
    NV_PICTURE_INFO = 0x101,
    NV_BITSTREAM = 0x102,
    NV_LUMA = 0x10c,
    NV_CHROMA = 0x11d,
    NV_PROB_TAB = 0x170,
    NV_REGS = 0x180,
    CODEC_VP9 = 9,
};

static uint64_t nv_address(const uint64_t *reg, unsigned index) { return (reg[index] & 0xffffffffu) << 8; }

// A decoded frame, tightly packed: a luma plane and one chroma plane per component (planar), or
// interleaved (NV12).
typedef struct DecFrame {
    int w, h, planar;
    uint8_t *y, *u, *v;
    int ystride, cstride;
    struct DecFrame *next;
} DecFrame;

static DecFrame *queue_head, *queue_tail;
static int queue_len;

static void queue_push(DecFrame *f) {
    f->next = NULL;
    if (queue_tail)
        queue_tail->next = f;
    else
        queue_head = f;
    queue_tail = f;
    if (++queue_len > 100) { // the oldest is dropped
        DecFrame *old = queue_head;
        queue_head = old->next;
        queue_len--;
        free(old);
    }
}

static DecFrame *queue_pop(void) {
    DecFrame *f = queue_head;
    if (!f) return NULL;
    queue_head = f->next;
    if (!queue_head) queue_tail = NULL;
    queue_len--;
    return f;
}

#ifdef HAVE_FFMPEG
static struct {
    int tried, ok;
    void *avcodec, *avutil;
    const AVCodec *(*find_decoder)(enum AVCodecID);
    AVCodecContext *(*alloc_context)(const AVCodec *);
    int (*open)(AVCodecContext *, const AVCodec *, AVDictionary **);
    AVPacket *(*packet_alloc)(void);
    int (*new_packet)(AVPacket *, int);
    void (*packet_free)(AVPacket **);
    int (*send_packet)(AVCodecContext *, const AVPacket *);
    int (*receive_frame)(AVCodecContext *, AVFrame *);
    AVFrame *(*frame_alloc)(void);
    void (*frame_free)(AVFrame **);
    void (*log_set_level)(int);
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frame;
    int64_t pts;
    int warned_format;
} ff;

static void *load_symbol(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) fprintf(stderr, "switch1: video: libavcodec has no %s\n", name);
    return p;
}

static int ffmpeg_open(void) {
    if (ff.tried) return ff.ok;
    ff.tried = 1;
    char name[64];
    snprintf(name, sizeof name, "libavcodec.so.%d", LIBAVCODEC_VERSION_MAJOR);
    ff.avcodec = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    snprintf(name, sizeof name, "libavutil.so.%d", LIBAVUTIL_VERSION_MAJOR);
    ff.avutil = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (!ff.avcodec || !ff.avutil) {
        fprintf(stderr, "switch1: video: libavcodec.so.%d / libavutil.so.%d not found, movies stay blank\n", LIBAVCODEC_VERSION_MAJOR, LIBAVUTIL_VERSION_MAJOR);
        return 0;
    }
    ff.find_decoder = load_symbol(ff.avcodec, "avcodec_find_decoder");
    ff.alloc_context = load_symbol(ff.avcodec, "avcodec_alloc_context3");
    ff.open = load_symbol(ff.avcodec, "avcodec_open2");
    ff.packet_alloc = load_symbol(ff.avcodec, "av_packet_alloc");
    ff.new_packet = load_symbol(ff.avcodec, "av_new_packet");
    ff.packet_free = load_symbol(ff.avcodec, "av_packet_free");
    ff.send_packet = load_symbol(ff.avcodec, "avcodec_send_packet");
    ff.receive_frame = load_symbol(ff.avcodec, "avcodec_receive_frame");
    ff.frame_alloc = load_symbol(ff.avutil, "av_frame_alloc");
    ff.frame_free = load_symbol(ff.avutil, "av_frame_free");
    ff.log_set_level = load_symbol(ff.avutil, "av_log_set_level");
    if (!ff.find_decoder || !ff.alloc_context || !ff.open || !ff.packet_alloc || !ff.new_packet || !ff.packet_free ||
        !ff.send_packet || !ff.receive_frame || !ff.frame_alloc || !ff.frame_free || !ff.log_set_level)
        return 0;
    ff.log_set_level(AV_LOG_ERROR);
    const AVCodec *codec = ff.find_decoder(AV_CODEC_ID_VP9);
    if (!codec) {
        fprintf(stderr, "switch1: video: libavcodec has no VP9 decoder\n");
        return 0;
    }
    ff.ctx = ff.alloc_context(codec);
    if (!ff.ctx || ff.open(ff.ctx, codec, NULL) < 0) {
        fprintf(stderr, "switch1: video: opening the VP9 decoder failed\n");
        return 0;
    }
    ff.pkt = ff.packet_alloc();
    ff.frame = ff.frame_alloc();
    ff.ok = ff.pkt && ff.frame;
    return ff.ok;
}

static DecFrame *copy_frame(const AVFrame *f) {
    int planar;
    if (f->format == AV_PIX_FMT_YUV420P)
        planar = 1;
    else if (f->format == AV_PIX_FMT_NV12)
        planar = 0;
    else {
        if (!ff.warned_format++) fprintf(stderr, "switch1: video: decoded pixel format %d is not handled\n", f->format);
        return NULL;
    }
    int w = f->width, h = f->height, cw = (w + 1) / 2, ch = (h + 1) / 2;
    DecFrame *d = calloc(1, sizeof *d);
    if (!d) return NULL;
    d->w = w;
    d->h = h;
    d->planar = planar;
    d->ystride = w;
    d->cstride = planar ? cw : cw * 2;
    size_t ysize = (size_t)w * h, csize = (size_t)d->cstride * ch;
    uint8_t *mem = malloc(ysize + csize * (planar ? 2 : 1));
    if (!mem) {
        free(d);
        return NULL;
    }
    d->y = mem;
    d->u = mem + ysize;
    d->v = planar ? mem + ysize + csize : NULL;
    for (int r = 0; r < h; r++) memcpy(d->y + (size_t)r * w, f->data[0] + (size_t)r * f->linesize[0], w);
    for (int r = 0; r < ch; r++) {
        memcpy(d->u + (size_t)r * d->cstride, f->data[1] + (size_t)r * f->linesize[1], d->cstride);
        if (planar) memcpy(d->v + (size_t)r * d->cstride, f->data[2] + (size_t)r * f->linesize[2], d->cstride);
    }
    return d;
}

static void decode_packet(const uint8_t *data, size_t size, int hidden) {
    if (!ffmpeg_open()) return;
    if (ff.new_packet(ff.pkt, (int)size) < 0) return;
    memcpy(ff.pkt->data, data, size);
    ff.pkt->pts = ff.pkt->dts = ff.pts++;
    int rc = ff.send_packet(ff.ctx, ff.pkt);
    ff.packet_free(&ff.pkt);
    ff.pkt = ff.packet_alloc();
    if (rc < 0) {
        if (trace_video()) fprintf(stderr, "[video] libavcodec refused a packet (%d)\n", rc);
        return;
    }
    if (hidden) return;
    while (ff.receive_frame(ff.ctx, ff.frame) >= 0) {
        DecFrame *d = copy_frame(ff.frame);
        if (d) queue_push(d);
    }
}
#else
static void decode_packet(const uint8_t *data, size_t size, int hidden) {
    (void)data;
    (void)size;
    (void)hidden;
}
#endif

static void vec_free(Vec *v) {
    free(v->p);
    *v = (Vec){0};
}

// One NVDEC frame: the bitstream and picture info are read, the frame's headers written and the
// decoder run. Eden holds a frame back to know the references of the next (see GetCurrentFrame).
static void vp9_decode(Vp9 *v, const uint64_t *reg) {
    PictureInfo pic;
    uint8_t *pic_mem = nvdrv_iova(nv_address(reg, NV_PICTURE_INFO), sizeof pic);
    if (!pic_mem) {
        fprintf(stderr, "switch1: video: the picture info is not mapped\n");
        return;
    }
    memcpy(&pic, pic_mem, sizeof pic);
    Vp9Frame cur = {0};
    Vp9Info *i = &cur.info;
    i->bitstream_size = pic.bitstream_size;
    memcpy(i->ref_frame_sign_bias, pic.ref_frame_sign_bias, 4);
    i->base_q_index = pic.base_q_index;
    i->y_dc_delta_q = pic.y_dc_delta_q;
    i->uv_dc_delta_q = pic.uv_dc_delta_q;
    i->uv_ac_delta_q = pic.uv_ac_delta_q;
    i->transform_mode = pic.tx_mode;
    i->interp_filter = pic.interp_filter;
    i->reference_mode = pic.reference_mode;
    i->log2_tile_cols = pic.log2_tile_cols;
    i->log2_tile_rows = pic.log2_tile_rows;
    memcpy(i->ref_deltas, pic.loop_filter.ref_deltas, 4);
    memcpy(i->mode_deltas, pic.loop_filter.mode_deltas, 2);
    i->frame_size = pic.current;
    i->first_level = pic.first_level;
    i->sharpness_level = pic.sharpness_level;
    i->is_key_frame = !!(pic.flags & F_KEY);
    i->intra_only = !!(pic.flags & F_INTRA_ONLY);
    i->last_frame_was_key = !!(pic.flags & F_LAST_KEY);
    i->error_resilient_mode = !!(pic.flags & F_ERROR_RESILIENT);
    i->last_frame_shown = !!(pic.flags & F_LAST_SHOWN);
    i->show_frame = 1;
    i->lossless = pic.lossless != 0;
    i->allow_high_precision_mv = pic.allow_high_precision_mv != 0;
    i->segment_enabled = pic.segmentation.enabled != 0;
    i->mode_ref_delta_enabled = pic.loop_filter.mode_ref_delta_enabled != 0;
    i->segmentation = pic.segmentation;
    EntropyProbs ent;
    uint8_t *ent_mem = nvdrv_iova(nv_address(reg, NV_PROB_TAB), sizeof ent);
    if (!ent_mem) {
        fprintf(stderr, "switch1: video: the probability table is not mapped\n");
        return;
    }
    memcpy(&ent, ent_mem, sizeof ent);
    entropy_convert(&ent, &i->entropy);
    memcpy(i->seg_tree_probs, ent.mb_segment_tree_probs, 7);
    memcpy(i->seg_pred_probs, ent.segment_pred_probs, 3);
    for (unsigned k = 0; k < 4; k++) i->frame_offsets[k] = nv_address(reg, NV_LUMA + k); // last, golden, altref, current
    uint8_t *bits = nvdrv_iova(nv_address(reg, NV_BITSTREAM), i->bitstream_size);
    if (!bits) {
        fprintf(stderr, "switch1: video: the bitstream is not mapped\n");
        return;
    }
    cur.bits.p = malloc(i->bitstream_size ? i->bitstream_size : 1);
    memcpy(cur.bits.p, bits, i->bitstream_size);
    cur.bits.len = cur.bits.cap = i->bitstream_size;

    // GetCurrentFrame: the frame decoded now is the one held back, whose references the new
    // frame tells.
    Vp9Frame decode_now;
    if (v->next.bits.len) {
        v->next.info.show_frame = cur.info.last_frame_shown;
        decode_now = v->next;
        v->next = cur;
    } else {
        decode_now = (Vp9Frame){.info = cur.info};
        decode_now.bits.p = malloc(cur.bits.len ? cur.bits.len : 1);
        memcpy(decode_now.bits.p, cur.bits.p, cur.bits.len);
        decode_now.bits.len = decode_now.bits.cap = cur.bits.len;
        vec_free(&v->next.bits);
        v->next = cur;
    }
    v->cur = decode_now.info;

    BitWriter uw = {0};
    compose_uncompressed_header(v, &uw);
    Vec comp = {0};
    compose_compressed_header(v, &comp);
    bw_u(&uw, (uint32_t)comp.len, 16);
    bw_flush(&uw);
    Vec frame = {0};
    size_t total = uw.out.len + comp.len + decode_now.bits.len;
    frame.p = malloc(total ? total : 1);
    memcpy(frame.p, uw.out.p, uw.out.len);
    memcpy(frame.p + uw.out.len, comp.p, comp.len);
    memcpy(frame.p + uw.out.len + comp.len, decode_now.bits.p, decode_now.bits.len);
    frame.len = total;
    int hidden = !v->cur.show_frame;
    if (trace_video())
        fprintf(stderr, "[video] vp9 frame %ux%u key %d hidden %d bitstream %u packet %zu\n", (unsigned)v->cur.frame_size.width,
                (unsigned)v->cur.frame_size.height, v->cur.is_key_frame, hidden, (unsigned)decode_now.info.bitstream_size, total);
    decode_packet(frame.p, frame.len, hidden);
    vec_free(&frame);
    vec_free(&uw.out);
    vec_free(&comp);
    vec_free(&decode_now.bits);
}

// ---- the VIC engine ------------------------------------------------------------------------------------

typedef struct {
    uint16_t r, g, b, a;
} Pixel;

enum { FMT_A8B8G8R8 = 31, FMT_A8R8G8B8 = 32, FMT_X8B8G8R8 = 35 };

typedef struct {
    uint32_t reg[0x450];
    Pixel *out;
    size_t out_len;
    int has_frame;
} Vic;

static void vic_read_slot(Pixel *slot, const uint64_t *cfg, const DecFrame *f, uint32_t out_w, uint32_t out_h) {
    uint32_t alpha = (uint32_t)bits(cfg[2], 32, 10);
    uint32_t iw = (uint32_t)f->w < out_w ? (uint32_t)f->w : out_w, ih = (uint32_t)f->h < out_h ? (uint32_t)f->h : out_h;
    for (uint32_t y = 0; y < ih; y++) {
        const uint8_t *luma = f->y + (size_t)y * f->ystride;
        const uint8_t *chroma = f->u + (size_t)(y / 2) * f->cstride;
        const uint8_t *chroma_v = f->planar ? f->v + (size_t)(y / 2) * f->cstride : NULL;
        Pixel *dst = slot + (size_t)y * out_w;
        for (uint32_t x = 0; x < iw; x++) {
            dst[x].r = (uint16_t)(luma[x] << 2);
            if (f->planar) { // chroma is duplicated across 2x2 pixels
                dst[x].g = (uint16_t)(chroma[x / 2] << 2);
                dst[x].b = (uint16_t)(chroma_v[x / 2] << 2);
            } else {
                dst[x].g = (uint16_t)(chroma[(x & ~1u) + 0] << 2);
                dst[x].b = (uint16_t)(chroma[(x & ~1u) + 1] << 2);
            }
            dst[x].a = (uint16_t)alpha;
        }
    }
}

static int32_t sext(uint64_t v, unsigned lo, unsigned n) {
    uint64_t x = bits(v, lo, n);
    if (x & (1ull << (n - 1))) x |= ~0ull << n;
    return (int32_t)(int64_t)x;
}

static uint32_t add_one(uint32_t v) { return v + (v > 0); }
static uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

// Blend of one slot into the output (no alpha blending: a single surface is all games use).
static void vic_blend(Vic *vic, const uint32_t *config, const uint64_t *slot_cfg, const uint64_t *matrix, const Pixel *slot,
                      uint32_t in_w, uint32_t out_w, uint32_t out_h) {
    uint32_t target_lr = config[6], target_tb = config[7]; // OutputConfig's target rectangle, at 0x18
    uint32_t sl = add_one((uint32_t)bits(slot_cfg[4], 0, 30)), sr = add_one((uint32_t)bits(slot_cfg[4], 32, 30));
    uint32_t st = add_one((uint32_t)bits(slot_cfg[5], 0, 30)), sb = add_one((uint32_t)bits(slot_cfg[5], 32, 30));
    uint32_t dl = add_one((uint32_t)bits(slot_cfg[6], 0, 14)), dr = add_one((uint32_t)bits(slot_cfg[6], 16, 14));
    uint32_t dt = add_one((uint32_t)bits(slot_cfg[6], 32, 14)), db = add_one((uint32_t)bits(slot_cfg[6], 48, 14));
    uint32_t rl = add_one(target_lr & 0x3fff), rr = add_one((target_lr >> 16) & 0x3fff);
    uint32_t rt = add_one(target_tb & 0x3fff), rb = add_one((target_tb >> 16) & 0x3fff);
    rl = umax(rl, dl);
    rr = umin(rr, dr);
    rt = umax(rt, dt);
    rb = umin(rb, db);
    sl = umax(sl, rl);
    sr = umin(sr, rr);
    st = umax(st, rt);
    sb = umin(sb, rb);
    sb = umin(sb, out_h);
    sr = umin(sr, out_w);
    uint32_t work_w = sr > sl ? sr - sl : 0, work_h = sb > st ? sb - st : 0;
    int enable = (int)bits(matrix[1], 63, 1);
    if (!enable) {
        uint32_t copy_w = umin(sr - sl, rr - rl);
        for (uint32_t y = 0; y < work_h; y++)
            memcpy(&vic->out[(size_t)(y + st) * out_w + rl], &slot[(size_t)(y + st) * in_w + sl], (size_t)copy_w * sizeof(Pixel));
        return;
    }
    int32_t c[3][4];
    for (int r = 0; r < 3; r++) {
        c[r][0] = sext(matrix[0], r * 20, 20);
        c[r][1] = sext(matrix[1], r * 20, 20);
        c[r][2] = sext(matrix[2], r * 20, 20);
        c[r][3] = sext(matrix[3], r * 20, 20);
    }
    int shift = (int)bits(matrix[0], 60, 4);
    int32_t lo = (int32_t)bits(slot_cfg[2], 0, 10), hi = (int32_t)bits(slot_cfg[2], 10, 10);
    (void)work_w;
    for (uint32_t y = st; y < sb; y++)
        for (uint32_t x = sl; x < sr; x++) {
            const Pixel *p = &slot[(size_t)y * in_w + x];
            int32_t v[3];
            for (int r = 0; r < 3; r++) {
                int32_t s = (int32_t)(p->r * c[r][0] + p->g * c[r][1] + p->b * c[r][2]);
                s >>= shift;
                s += c[r][3];
                s >>= 8;
                v[r] = s < lo ? lo : s > hi ? hi : s;
            }
            int32_t a = p->a < lo ? lo : p->a > hi ? hi : p->a;
            vic->out[(size_t)y * out_w + x] = (Pixel){(uint16_t)v[0], (uint16_t)v[1], (uint16_t)v[2], (uint16_t)a};
        }
}

// The byte offset of (x_byte, y) in a block linear surface whose blocks are 1 << block_height gobs
// tall and `gobs_per_row` gobs wide.
static size_t block_linear_offset(uint32_t x, uint32_t y, uint32_t gobs_per_row, uint32_t block_height) {
    uint32_t block_rows = 8u << block_height;
    size_t block_size = 512u << block_height;
    size_t block_y = y / block_rows, in_block_y = y % block_rows;
    size_t gob_y = in_block_y / 8, y_in_gob = in_block_y % 8;
    size_t gob_x = x / 64, x_in_gob = x % 64;
    size_t gob_offset = (x_in_gob / 32) * 256 + ((y_in_gob % 8) / 2) * 64 + ((x_in_gob % 32) / 16) * 32 + (y_in_gob % 2) * 16 + x_in_gob % 16;
    return block_y * gobs_per_row * block_size + gob_x * block_size + gob_y * 512 + gob_offset;
}

static void vic_write_abgr(Vic *vic, const uint32_t *config, uint32_t format) {
    const uint32_t *osc = config + 8; // OutputSurfaceConfig at 0x20
    uint32_t kind = (osc[0] >> 11) & 0xf, block_height = (osc[0] >> 15) & 0xf;
    uint32_t surf_w = (osc[1] & 0x3fff) + 1, surf_h = ((osc[1] >> 14) & 0x3fff) + 1;
    uint32_t luma_w = (osc[2] & 0x3fff) + 1, luma_h = ((osc[2] >> 14) & 0x3fff) + 1;
    uint32_t stride = (luma_w * 4 + 0xf) & ~0xfu;
    uint32_t w = umin(surf_w, luma_w), h = umin(surf_h, luma_h);
    uint64_t addr = (uint64_t)vic->reg[0x1c8] << 8;
    size_t gobs_per_row = (luma_w * 4 + 63) / 64;
    size_t size = kind == 0 ? (size_t)stride * luma_h
                            : (size_t)((luma_h + (8u << block_height) - 1) / (8u << block_height)) * gobs_per_row * (512u << block_height);
    uint8_t *dst = nvdrv_iova(addr, size);
    if (!dst) {
        fprintf(stderr, "switch1: video: the output surface is not mapped\n");
        return;
    }
    if (kind > 1) rt_fatal("switch1: video: output block kind %u is not implemented", kind);
    for (uint32_t y = 0; y < h; y++) {
        const Pixel *src = &vic->out[(size_t)y * surf_w];
        for (uint32_t x = 0; x < w; x++) {
            uint8_t px[4];
            if (format == FMT_A8R8G8B8) {
                px[0] = (uint8_t)(src[x].b >> 2);
                px[1] = (uint8_t)(src[x].g >> 2);
                px[2] = (uint8_t)(src[x].r >> 2);
            } else {
                px[0] = (uint8_t)(src[x].r >> 2);
                px[1] = (uint8_t)(src[x].g >> 2);
                px[2] = (uint8_t)(src[x].b >> 2);
            }
            px[3] = (uint8_t)(src[x].a >> 2);
            size_t at = kind == 0 ? (size_t)y * stride + (size_t)x * 4 : block_linear_offset(x * 4, y, (uint32_t)gobs_per_row, block_height);
            memcpy(dst + at, px, 4);
        }
    }
}

static void vic_execute(Vic *vic) {
    uint8_t *cfg_mem = nvdrv_iova((uint64_t)vic->reg[0x1c2] << 8, 0x610);
    if (!cfg_mem) {
        fprintf(stderr, "switch1: video: the VIC configuration is not mapped\n");
        return;
    }
    uint32_t config[0x610 / 4];
    memcpy(config, cfg_mem, sizeof config);
    uint32_t format = config[8] & 0x7f;
    uint32_t out_w = (config[9] & 0x3fff) + 1, out_h = ((config[9] >> 14) & 0x3fff) + 1;
    size_t need = (size_t)out_w * out_h;
    if (need != vic->out_len) {
        free(vic->out);
        vic->out = calloc(need, sizeof(Pixel));
        vic->out_len = need;
        vic->has_frame = 0;
    }
    int decoded = 0;
    for (int i = 0; i < 8; i++) {
        const uint64_t *slot = (const uint64_t *)(config + 0x90 / 4 + i * 0xb0 / 4);
        if (!(slot[0] & 1)) continue;
        DecFrame *f = queue_pop();
        if (!f) {
            if (trace_video()) fprintf(stderr, "[video] vic slot %d found no decoded frame\n", i);
            continue;
        }
        // The slot's surface config is the 0x10 bytes at +0x40: its second word holds the size.
        const uint32_t *sc = (const uint32_t *)((const uint8_t *)slot + 0x40);
        uint32_t slot_w = (sc[1] & 0x3fff) + 1, slot_h = ((sc[1] >> 14) & 0x3fff) + 1;
        Pixel *pixels = calloc((size_t)slot_w * slot_h, sizeof(Pixel));
        if (!pixels) {
            free(f->y);
            free(f);
            continue;
        }
        vic_read_slot(pixels, slot, f, slot_w, slot_h);
        if (trace_video()) fprintf(stderr, "[video] vic slot %d: frame %dx%d into %ux%u, output %ux%u format %#x\n", i, f->w, f->h, slot_w, slot_h, out_w, out_h, format);
        vic_blend(vic, config, slot, (const uint64_t *)((const uint8_t *)slot + 0x60), pixels, slot_w, out_w, out_h);
        free(pixels);
        free(f->y);
        free(f);
        decoded = 1;
    }
    if (decoded)
        vic->has_frame = 1;
    else if (!vic->has_frame)
        return;
    switch (format) {
    case FMT_A8B8G8R8:
    case FMT_X8B8G8R8:
    case FMT_A8R8G8B8: vic_write_abgr(vic, config, format); break;
    default: rt_fatal("switch1: video: VIC output pixel format %#x is not implemented", format);
    }
}

// ---- host1x command streams -------------------------------------------------------------------------------

#define MAX_CHANNELS 256

typedef struct {
    int vic; // 0: NVDEC, 1: VIC
    uint32_t cls, method0;
    uint64_t nv[NV_REGS];
    Vp9 vp9;
    int codec;
    Vic vic_state;
} Channel;

static Channel *channels[MAX_CHANNELS];

static void nvdec_method(Channel *c, uint32_t method, uint32_t arg) {
    if (method >= NV_REGS) return;
    c->nv[method] = arg;
    if (method == NV_SET_CODEC) {
        c->codec = (int)arg;
    } else if (method == NV_EXECUTE) {
        if (c->codec == CODEC_VP9)
            vp9_decode(&c->vp9, c->nv);
        else
            rt_fatal("switch1: video: NVDEC codec %d is not implemented", c->codec);
    }
}

static void vic_method(Channel *c, uint32_t method, uint32_t arg) {
    if (method >= 0x450) return;
    c->vic_state.reg[method] = arg;
    if (method == 0xc0) vic_execute(&c->vic_state);
}

static void execute_command(Channel *c, uint32_t method, uint32_t arg) {
    if (c->cls == 1) return; // host1x's own class: waits for syncpoints, which are reached
    switch (method) {
    case 0x10: c->method0 = arg; break;
    case 0x11: // the data of the method named by the previous
        if (trace_video()) fprintf(stderr, "[video] %s method %#x = %#x\n", c->vic ? "vic" : "nvdec", c->method0, arg);
        if (c->vic)
            vic_method(c, c->method0, arg);
        else
            nvdec_method(c, c->method0, arg);
        break;
    default: break; // IncSyncpt (the submission carries the counts) and the rest of the interface
    }
}

void video_run(int chan, int vic, const uint32_t *w, uint32_t n) {
    if (chan < 0 || chan >= MAX_CHANNELS) return;
    Channel *c = channels[chan];
    if (!c || c->vic != vic) {
        free(channels[chan]);
        c = channels[chan] = calloc(1, sizeof *c);
        c->vic = vic;
        c->cls = vic ? 0x5d : 0xf0;
    }
    uint32_t mask = 0, offset = 0, count = 0;
    int incrementing = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = w[i];
        if (mask) {
            unsigned lsb = (unsigned)__builtin_ctz(mask);
            mask &= ~(1u << lsb);
            execute_command(c, offset + lsb, v);
            continue;
        }
        if (count) {
            count--;
            execute_command(c, offset, v);
            if (incrementing) offset++;
            continue;
        }
        switch (v >> 28) {
        case 0: // SetClass
            mask = v & 0x3f;
            offset = (v >> 16) & 0xfff;
            c->cls = (v >> 6) & 0x3ff;
            break;
        case 1: // Incrementing
        case 2: // NonIncrementing
            count = v & 0xffff;
            offset = (v >> 16) & 0xfff;
            incrementing = (v >> 28) == 1;
            break;
        case 3: // Mask
            mask = v & 0xffff;
            offset = (v >> 16) & 0xfff;
            break;
        case 4: // Immediate
            offset = (v >> 16) & 0xfff;
            execute_command(c, offset, v & 0xffff);
            break;
        default: rt_fatal("switch1: video: host1x command %#010x (word %u of %u) is not implemented", v, i, n);
        }
    }
}
