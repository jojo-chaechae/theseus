// "audren:u": the audio renderer. A title describes voices (wave buffers of samples to play),
// mixes, effects and sinks in update requests; the renderer mixes a frame every
// sample_count / sample_rate seconds (5 ms), gives it to the audio sink and signals the title's
// event. The sink's queue paces the renderer, so a title follows the output device's clock.
//
// A frame: every started voice decodes (PCM16, float, ADPCM) from its wave buffers, resamples to
// the renderer's rate, passes its biquad filters and its volume, and adds into the mix buffers of
// its destination mix, by the volumes of its channel resources. Sub mixes then add into their
// destination mixes by their mix volume matrices, from the farthest from the final mix inward;
// the final mix's volume applies and a device sink plays its buffers.
//
// An update request is a header with each section's size, then the sections in order: behavior,
// memory pools, voice channel resources, voices, effects, splitters, mixes, sinks, performance.
// The response holds a status per memory pool, voice, effect and sink, then performance,
// behavior (errors) and render info. Layouts and decoding follow Eden's audio_core (see
// THIRD_PARTY.md).
#include "horizon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    AUDIO_INVALID_UPDATE_INFO = 0x5299, // audio (153): invalid update info (41)
    WAVE_BUFFERS = 4,
    HEADER = 0x40,
    MAX_MIX = 24,      // mix buffers of a mix, and mixes' volume matrix size
    MAX_CHANNELS = 6,  // channels of a voice
    TEMP = 0x3f00,    // source samples of a voice in a frame
    UNUSED_MIX = 0x7fffffff,
    UNUSED_SPLITTER = -1,
    QUEUE_FRAMES = 24, // frames kept queued in the sink (120 ms: the device takes it in blocks, and the title
                       // and this process are not scheduled at a fixed rate)
    FMT_PCM16 = 2,
    FMT_FLOAT = 5,
    FMT_ADPCM = 6,
};

// The renderer revision a title asks for: "REV" and a number in the top byte.
static uint32_t revision_num(uint32_t rev) { return (rev - 0x30564552u) >> 24; } // 'R' 'E' 'V' '0'

typedef struct {
    uint64_t addr, size, ctx, ctx_size;
    int32_t start, end, loop_count;
    uint32_t loop_start, loop_end;
    uint8_t loop, stream_ended, sent;
} WaveBuffer;

typedef struct {
    uint8_t enabled;
    float b[3], a[2];
    double s[4]; // state
} Biquad;

typedef struct {
    int in_use, is_new, listed;
    int state; // VS_*
    uint32_t sample_rate, channels, format;
    float pitch, volume, prev_volume;
    int32_t mix_id, splitter_id;
    uint32_t res[MAX_CHANNELS];
    uint64_t data_addr, data_size; // ADPCM coefficients
    uint32_t src_flags;            // bit 0: played count resets at a loop; bit 1: no sample rate conversion
    Biquad bq[MAX_CHANNELS][2];
    WaveBuffer wb[WAVE_BUFFERS];
    uint8_t valid[WAVE_BUFFERS];
    uint32_t index;       // the wave buffer playing
    uint32_t offset;      // samples played of it
    int32_t loops;        // loops done of it
    double fraction;      // position between source samples, after the last output
    int16_t hist[MAX_CHANNELS]; // the last source sample of each channel
    int16_t adpcm[3];     // header, yn0, yn1
    uint64_t played;
    uint32_t consumed;
    uint32_t flush;
} Voice;

enum { VS_STARTED, VS_STOPPED, VS_REQUEST_STOP, VS_PAUSED };

typedef struct {
    float mix[MAX_MIX], prev[MAX_MIX];
    int in_use;
} ChannelRes;

// A splitter destination: a mix, with a volume for each of its buffers. They chain into a splitter.
typedef struct {
    float mix[MAX_MIX], prev[MAX_MIX];
    int32_t mix_id, next;
    int in_use, need_update;
} SplitDest;

typedef struct {
    int32_t first;
    uint32_t count;
} SplitInfo;

typedef struct {
    float volume;
    int32_t buffer_count, buffer_offset;
    int in_use;
    int32_t mix_id, dest, splitter;
    int32_t distance;
    float tr_peak;
    uint32_t tr_voices;
    float vol[MAX_MIX][MAX_MIX];
} Mix;

typedef struct {
    pthread_mutex_t lock;
    uint32_t sample_rate, sample_count, mix_buffers, voices, sinks, effects, splitter_infos, revision;
    uint32_t pools;
    SplitInfo *spl;
    SplitDest *sdst;
    uint32_t nspl, nsdst;
    Voice *voice;
    ChannelRes *res;
    uint32_t nres;
    Mix *mixes;
    uint32_t nmix;
    uint32_t *sorted; // mix ids, farthest from the final mix first
    float *mixbuf;    // mix_buffers x sample_count
    int16_t *tmp;     // MAX_CHANNELS x TEMP source samples
    int16_t *out;     // the frame given to the sink
    float *scratch;   // MAX_CHANNELS x sample_count: a voice's decoded channels
    uint32_t sink_open_ch;
    uint8_t *effect_enabled;
    int sink_on;      // a device sink is described
    uint32_t sink_channels;
    int8_t sink_in[MAX_CHANNELS];
    Sink *sink;
    int warned_effects;
    int trace;               // THESEUS_TRACE_AUDIO
    uint64_t tr_next;        // frames: next summary
    uint32_t tr_live, tr_starved, tr_loud;
    float tr_peak;
    uint32_t tr_clip;
    uint32_t tr_effects[16]; // enabled effects by type
    float tr_chan[MAX_CHANNELS];
    uint32_t tr_fmt[8];
    uint32_t tr_state[4], tr_empty, tr_nomix;
    uint32_t tr_sv, tr_sd, tr_st;
    float tr_svol;
    int started;
    uint64_t frames;
    KObj *event;
    uint32_t time_limit;
    uint32_t voice_drop; // the float's bits
} Renderer;

static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static float rdf(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

// ---- decoding ---------------------------------------------------------------------------------

static int16_t clamp16(int32_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : (int16_t)v; }

// Samples of the wave buffer from `start` + `offset`, up to `want`, for every channel into r->tmp at
// `pos`. Returns how many.
static uint32_t decode_pcm(Renderer *r, Voice *v, const WaveBuffer *w, int32_t start, int32_t end, uint32_t offset,
                           uint32_t want, uint32_t pos) {
    if (!w->addr || !w->size || start >= end) return 0;
    int64_t left = (int64_t)end - start - offset;
    uint32_t n = left < 0 ? 0 : (uint32_t)left < want ? (uint32_t)left : want;
    uint32_t ch = v->channels;
    size_t bytes = v->format == FMT_FLOAT ? 4 : 2;
    const uint8_t *src = (const uint8_t *)w->addr + ((uint64_t)start + offset) * ch * bytes;
    for (uint32_t c = 0; c < ch; c++) {
        int16_t *o = r->tmp + (size_t)c * TEMP + pos;
        for (uint32_t i = 0; i < n; i++) {
            const uint8_t *s = src + ((size_t)i * ch + c) * bytes;
            if (v->format == FMT_FLOAT) {
                float f;
                memcpy(&f, s, 4);
                o[i] = clamp16((int32_t)(f * 32767.0f));
            } else {
                int16_t x;
                memcpy(&x, s, 2);
                o[i] = x;
            }
        }
    }
    return n;
}

static int32_t adpcm_step(uint32_t index) {
    // 0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1
    return index < 8 ? (int32_t)index : (int32_t)index - 16;
}

static uint32_t decode_adpcm(Renderer *r, Voice *v, const WaveBuffer *w, int32_t start, int32_t end, uint32_t offset,
                             uint32_t want, uint32_t pos) {
    enum { SAMPLES_PER_FRAME = 14, NIBBLES_PER_FRAME = 16 };
    if (!w->addr || !w->size || end < start) return 0;
    uint64_t e = (uint64_t)(end % SAMPLES_PER_FRAME) + (uint64_t)NIBBLES_PER_FRAME * (uint64_t)(end / SAMPLES_PER_FRAME);
    e += end % SAMPLES_PER_FRAME ? 3 : 1;
    if (w->size < e / 2) return 0;
    int64_t start_pos = (int64_t)start + offset;
    int64_t avail = end - start_pos;
    uint32_t todo = avail < 0 ? 0 : (uint32_t)avail < want ? (uint32_t)avail : want;
    if (!todo) return 0;
    uint32_t to_read = todo;
    uint32_t in_frame = (uint32_t)(start_pos % SAMPLES_PER_FRAME);
    uint64_t position = (uint64_t)(start_pos / SAMPLES_PER_FRAME) * NIBBLES_PER_FRAME + in_frame;
    if (in_frame) position += 2;
    const uint8_t *data = (const uint8_t *)w->addr + position / 2;
    int16_t coefs[16] = {0};
    memcpy(coefs, (const void *)v->data_addr, v->data_size < sizeof coefs ? v->data_size : sizeof coefs);
    uint8_t header = (uint8_t)v->adpcm[0];
    int32_t yn0 = v->adpcm[1], yn1 = v->adpcm[2];
    uint8_t scale = header & 0xf;
    int32_t c0 = coefs[((header >> 4) & 7) * 2], c1 = coefs[((header >> 4) & 7) * 2 + 1];
    int16_t *o = r->tmp + pos;
    uint32_t ri = 0, wi = 0;
    while (to_read > 0) {
        if (position % NIBBLES_PER_FRAME == 0) {
            header = data[ri++];
            scale = header & 0xf;
            c0 = coefs[((header >> 4) & 7) * 2];
            c1 = coefs[((header >> 4) & 7) * 2 + 1];
            position += 2;
            if (to_read >= SAMPLES_PER_FRAME) {
                for (uint32_t i = 0; i < SAMPLES_PER_FRAME / 2; i++) {
                    for (int half = 0; half < 2; half++) {
                        int32_t code = adpcm_step(half == 0 ? (data[ri + i] >> 4) & 0xf : data[ri + i] & 0xf);
                        int32_t xn = code * (1 << scale);
                        int32_t sample = ((xn << 11) + 0x400 + c0 * yn0 + c1 * yn1) >> 11;
                        yn1 = yn0;
                        yn0 = clamp16(sample);
                        o[wi++] = (int16_t)yn0;
                    }
                }
                ri += SAMPLES_PER_FRAME / 2;
                position += SAMPLES_PER_FRAME;
                to_read -= SAMPLES_PER_FRAME;
                continue;
            }
        }
        uint8_t code = data[ri];
        if (position & 1) {
            code &= 0xf;
            ri++;
        } else {
            code >>= 4;
        }
        int32_t xn = adpcm_step(code) * (1 << scale);
        int32_t sample = ((xn << 11) + 0x400 + c0 * yn0 + c1 * yn1) >> 11;
        yn1 = yn0;
        yn0 = clamp16(sample);
        o[wi++] = (int16_t)yn0;
        position++;
        to_read--;
    }
    v->adpcm[0] = header;
    v->adpcm[1] = (int16_t)yn0;
    v->adpcm[2] = (int16_t)yn1;
    return todo;
}

static void end_wave_buffer(Voice *v) {
    WaveBuffer *w = &v->wb[v->index];
    v->valid[v->index] = 0;
    v->loops = 0;
    if (w->stream_ended) v->played = 0;
    v->index = (v->index + 1) % WAVE_BUFFERS;
    v->consumed++;
}

// One frame of a voice's source samples at the renderer's rate, for each channel into `dst`
// (MAX_CHANNELS arrays of sample_count). Returns 0 when the voice makes no sound this frame.
static int voice_decode(Renderer *r, Voice *v, float *dst) {
    uint32_t count = r->sample_count;
    double ratio = (v->src_flags & 2) ? 1.0 : (double)v->sample_rate / r->sample_rate * v->pitch;
    double want_d = v->fraction + count * ratio;
    if (want_d < 0 || want_d >= TEMP - 8) return 0;
    uint32_t to_read = (uint32_t)want_d;
    uint32_t pos = ratio == 1.0 && v->fraction == 0 ? 0u : 1u; // [0]: the previous frame's last sample
    uint32_t got = 0;
    while (got < to_read) {
        if (!v->valid[v->index]) break; // starved
        WaveBuffer *w = &v->wb[v->index];
        if (v->offset == 0 && v->format == FMT_ADPCM && w->ctx) memcpy(v->adpcm, (const void *)w->ctx, 6);
        int32_t start = w->start, end = w->end;
        if (w->loop && v->loops > 0 && w->loop_start <= w->loop_end) start = (int32_t)w->loop_start, end = (int32_t)w->loop_end;
        uint32_t n;
        switch (v->format) {
        case FMT_PCM16:
        case FMT_FLOAT:
            n = decode_pcm(r, v, w, start, end, v->offset, to_read - got, pos + got);
            break;
        case FMT_ADPCM:
            if (v->channels != 1) rt_fatal("switch1: audren: an ADPCM voice of %u channels", v->channels);
            n = decode_adpcm(r, v, w, start, end, v->offset, to_read - got, pos + got);
            break;
        default:
            rt_fatal("switch1: audren: sample format %u is not implemented", v->format);
        }
        v->played += n;
        got += n;
        v->offset += n;
        if (n && v->offset < (uint32_t)(end - start)) continue;
        v->offset = 0;
        if (w->loop) {
            v->loops++;
            if (w->loop_count >= 0 && (v->loops > w->loop_count || n == 0)) end_wave_buffer(v);
            if (n == 0) break;
            if (v->src_flags & 1) v->played = 0;
        } else {
            end_wave_buffer(v);
        }
    }
    uint32_t ch = v->channels > MAX_CHANNELS ? MAX_CHANNELS : v->channels;
    for (uint32_t c = 0; c < ch; c++) {
        int16_t *t = r->tmp + (size_t)c * TEMP;
        if (pos == 0) {
            for (uint32_t i = 0; i < count; i++) dst[c * count + i] = i < got ? (float)t[i] : 0.0f;
            if (got) v->hist[c] = t[got - 1];
        } else {
            t[0] = v->hist[c];
            for (uint32_t i = got; i < to_read; i++) t[1 + i] = 0;
            t[to_read + 1] = t[to_read];
            for (uint32_t i = 0; i < count; i++) {
                double p = v->fraction + i * ratio;
                uint32_t k = (uint32_t)p;
                double f = p - k;
                dst[c * count + i] = (float)(t[k] * (1.0 - f) + t[k + 1] * f);
            }
            v->hist[c] = t[to_read];
        }
    }
    v->fraction = pos == 0 ? 0.0 : v->fraction + count * ratio - to_read;
    return 1;
}

static void biquad_apply(Biquad *q, float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        double in = x[i];
        double out = in * q->b[0] + q->s[0] * q->b[1] + q->s[1] * q->b[2] + q->s[2] * q->a[0] + q->s[3] * q->a[1];
        if (out > 2147483647.0) out = 2147483647.0;
        if (out < -2147483648.0) out = -2147483648.0;
        q->s[1] = q->s[0];
        q->s[0] = in;
        q->s[3] = q->s[2];
        q->s[2] = out;
        x[i] = (float)out;
    }
}

// ---- rendering --------------------------------------------------------------------------------

// Adds `in` scaled by a volume ramped from `v0` to `v1` into `out`.
static void add_ramp(float *out, const float *in, uint32_t n, float v0, float v1) {
    if (v0 == v1) {
        if (v1 == 0.0f) return;
        for (uint32_t i = 0; i < n; i++) out[i] += in[i] * v1;
        return;
    }
    float step = (v1 - v0) / (float)n;
    for (uint32_t i = 0; i < n; i++) out[i] += in[i] * (v0 + step * (float)i);
}

// The destination at `pos` of a splitter's chain, or NULL.
static SplitDest *split_at(Renderer *r, int32_t splitter, uint32_t pos) {
    if (splitter < 0 || (uint32_t)splitter >= r->nspl) return NULL;
    int32_t d = r->spl[splitter].first;
    if (pos > r->nsdst) return NULL; // a chain that loops back on itself
    for (uint32_t i = 0; i < pos && d >= 0; i++) d = r->sdst[d].next;
    return d >= 0 ? &r->sdst[d] : NULL;
}

static Mix *split_target(Renderer *r, const SplitDest *d) {
    if (!d->in_use || d->mix_id < 0 || (uint32_t)d->mix_id >= r->nmix || !r->mixes[d->mix_id].in_use) return NULL;
    return &r->mixes[d->mix_id];
}

// One frame of a voice: what it plays, buffer by buffer. With r->lock held.
static void voice_frame(Renderer *r, Voice *v) {
    if (v->flush) { // FlushWaveBuffers: drop the next buffers unplayed
        uint32_t w = v->index;
        for (uint32_t i = 0; i < v->flush; i++, w = (w + 1) % WAVE_BUFFERS) {
            v->wb[w].sent = 1;
            if (v->valid[w]) {
                v->valid[w] = 0;
                v->consumed++;
                if (v->index == w) v->index = (v->index + 1) % WAVE_BUFFERS, v->offset = 0, v->loops = 0;
            }
        }
        v->flush = 0;
    }
    if (r->trace && v->state < 4) r->tr_state[v->state]++;
    switch (v->state) {
    case VS_REQUEST_STOP:
        for (int i = 0; i < WAVE_BUFFERS; i++) {
            v->wb[i].sent = 1;
            if (v->valid[i]) {
                v->valid[i] = 0;
                v->index = (v->index + 1) % WAVE_BUFFERS;
                v->consumed++;
            }
        }
        v->offset = 0;
        v->loops = 0;
        v->played = 0;
        v->fraction = 0;
        memset(v->hist, 0, sizeof v->hist);
        memset(v->bq, 0, sizeof v->bq);
        v->state = VS_STOPPED;
        return;
    case VS_STARTED:
        break;
    default:
        return;
    }
    for (int i = 0; i < WAVE_BUFFERS; i++)
        if (!v->wb[i].sent) {
            v->valid[i] = 1;
            v->wb[i].sent = 1;
        }
    int live = 0;
    for (int i = 0; i < WAVE_BUFFERS; i++) live |= v->valid[i];
    if (!live) {
        if (r->trace) r->tr_empty++;
        return;
    }

    uint32_t n = r->sample_count;
    float *scratch = r->scratch;
    if (!voice_decode(r, v, scratch)) {
        if (r->trace) r->tr_starved++;
        return;
    }
    if (r->trace) {
        float pk = 0;
        for (uint32_t i = 0; i < n * (v->channels > MAX_CHANNELS ? MAX_CHANNELS : v->channels); i++)
            if (fabsf(scratch[i]) > pk) pk = fabsf(scratch[i]);
        r->tr_live++;
        if (v->format < 8) r->tr_fmt[v->format]++;
        if (v->mix_id >= 0 && (uint32_t)v->mix_id < r->nmix) r->mixes[v->mix_id].tr_voices++;
        if (pk > 24000.0f && v->volume > 0.0f) {
            r->tr_loud++;
            rt_log("[audio] loud voice at frame %llu: fmt %u rate %u ch %u pitch %g vol %g peak %.0f mix %d split %d bq %d/%d wave %llx+%llx %d..%d\n",
                    (unsigned long long)r->frames, v->format, v->sample_rate, v->channels, v->pitch, v->volume, pk,
                    v->mix_id, v->splitter_id, v->bq[0][0].enabled, v->bq[0][1].enabled,
                    (unsigned long long)v->wb[v->index].addr, (unsigned long long)v->wb[v->index].size,
                    v->wb[v->index].start, v->wb[v->index].end);
        }
    }

    int32_t mix_id = v->mix_id;
    int split = mix_id == UNUSED_MIX && v->splitter_id != UNUSED_SPLITTER;
    Mix *m = mix_id >= 0 && (uint32_t)mix_id < r->nmix && r->mixes[mix_id].in_use ? &r->mixes[mix_id] : NULL;
    uint32_t ch = v->channels > MAX_CHANNELS ? MAX_CHANNELS : v->channels;
    for (uint32_t c = 0; c < ch; c++) {
        for (int b = 0; b < 2; b++)
            if (v->bq[c][b].enabled) biquad_apply(&v->bq[c][b], scratch + c * n, n);
        if (split) {
            if (r->trace && c == 0) r->tr_sv++;
            uint32_t step = ch ? ch : 1;
            for (uint32_t pos = c; ; pos += step) {
                SplitDest *d = split_at(r, v->splitter_id, pos);
                if (!d) break;
                if (r->trace) r->tr_sd++;
                Mix *t = split_target(r, d);
                if (!t) continue;
                if (r->trace) {
                    r->tr_st++;
                    for (int32_t i = 0; i < t->buffer_count && i < MAX_MIX; i++)
                        if (d->mix[i] * v->volume > r->tr_svol) r->tr_svol = d->mix[i] * v->volume;
                }
                for (int32_t i = 0; i < t->buffer_count && i < MAX_MIX; i++)
                    add_ramp(r->mixbuf + (size_t)(t->buffer_offset + i) * n, scratch + c * n, n, d->prev[i] * v->prev_volume,
                             d->mix[i] * v->volume);
                d->need_update = 1;
            }
            continue;
        }
        if (!m) continue;
        if (v->res[c] >= r->nres) rt_fatal("switch1: audren: voice channel resource %u of %u", v->res[c], r->nres);
        ChannelRes *cr = &r->res[v->res[c]];
        float vol0 = v->prev_volume, vol1 = v->volume;
        for (int32_t i = 0; i < m->buffer_count && i < MAX_MIX; i++) {
            float *out = r->mixbuf + (size_t)(m->buffer_offset + i) * n;
            float a = cr->prev[i] * vol0, b = cr->mix[i] * vol1;
            add_ramp(out, scratch + c * n, n, a, b);
        }
        memcpy(cr->prev, cr->mix, sizeof cr->prev);
    }
    v->prev_volume = v->volume;
}

static void render_frame(Renderer *r) {
    uint32_t n = r->sample_count;
    memset(r->mixbuf, 0, (size_t)r->mix_buffers * n * sizeof(float));
    for (uint32_t i = 0; i < r->voices; i++)
        if (r->voice[i].in_use) {
            voice_frame(r, &r->voice[i]);
            r->voice[i].is_new = 0;
        }
    for (uint32_t i = 0; i < r->nsdst; i++) {
        SplitDest *d = &r->sdst[i];
        if (d->in_use && d->need_update) memcpy(d->prev, d->mix, sizeof d->prev);
        d->need_update = 0;
    }
    Mix *final = NULL;
    for (uint32_t k = 0; k < r->nmix; k++) {
        Mix *m = &r->mixes[r->sorted[k]];
        if (!m->in_use) continue;
        if (r->trace)
            for (int32_t i = 0; i < m->buffer_count && i < MAX_MIX; i++) {
                const float *b = r->mixbuf + (size_t)(m->buffer_offset + i) * n;
                for (uint32_t q = 0; q < n; q++)
                    if (fabsf(b[q]) > m->tr_peak) m->tr_peak = fabsf(b[q]);
            }
        if (m->mix_id == 0) {
            final = m;
            continue;
        }
        if (m->dest == UNUSED_MIX) {
            for (uint32_t pos = 0; m->buffer_count > 0; pos++) {
                SplitDest *d = split_at(r, m->splitter, pos);
                if (!d) break;
                Mix *t = split_target(r, d);
                if (!t) continue;
                const float *in = r->mixbuf + (size_t)(m->buffer_offset + (int32_t)(pos % (uint32_t)m->buffer_count)) * n;
                for (int32_t i = 0; i < t->buffer_count && i < MAX_MIX; i++) {
                    float vol = m->volume * d->mix[i];
                    if (vol != 0.0f) add_ramp(r->mixbuf + (size_t)(t->buffer_offset + i) * n, in, n, vol, vol);
                }
            }
            continue;
        }
        if (m->dest < 0 || (uint32_t)m->dest >= r->nmix || !r->mixes[m->dest].in_use) continue;
        Mix *d = &r->mixes[m->dest];
        for (int32_t i = 0; i < m->buffer_count && i < MAX_MIX; i++)
            for (int32_t j = 0; j < d->buffer_count && j < MAX_MIX; j++) {
                float vol = m->volume * m->vol[i][j];
                if (vol != 0.0f)
                    add_ramp(r->mixbuf + (size_t)(d->buffer_offset + j) * n, r->mixbuf + (size_t)(m->buffer_offset + i) * n, n, vol, vol);
            }
    }
    uint32_t ch = r->sink_on ? r->sink_channels : 2;
    for (uint32_t i = 0; i < n * ch; i++) r->out[i] = 0;
    if (final && r->sink_on) {
        for (int32_t i = 0; i < final->buffer_count; i++) {
            float *b = r->mixbuf + (size_t)(final->buffer_offset + i) * n;
            for (uint32_t s = 0; s < n; s++) b[s] *= final->volume;
        }
        for (uint32_t c = 0; c < ch; c++) {
            int32_t in = r->sink_in[c];
            if (in < 0 || in >= final->buffer_count) continue;
            const float *b = r->mixbuf + (size_t)(final->buffer_offset + in) * n;
            for (uint32_t s = 0; s < n; s++) {
                float x = b[s];
                if (r->trace) {
                    if (fabsf(x) > r->tr_chan[c]) r->tr_chan[c] = fabsf(x);
                    if (fabsf(x) > r->tr_peak) r->tr_peak = fabsf(x);
                    if (fabsf(x) > 32767.0f) r->tr_clip++;
                }
                r->out[s * ch + c] = x > 32767.0f ? 32767 : x < -32768.0f ? -32768 : (int16_t)x;
            }
        }
    }
    if (r->trace && r->frames >= r->tr_next) {
        r->tr_next = r->frames + r->sample_rate / r->sample_count;
        rt_log("[audio] frame %llu: voices live %u starved %u loud %u, final peak %.0f clipped %u, sink queued %u, effects",
                (unsigned long long)r->frames, r->tr_live, r->tr_starved, r->tr_loud, r->tr_peak, r->tr_clip,
                r->sink ? sink_queued(r->sink) : 0);
        for (int i = 0; i < 16; i++) if (r->tr_effects[i]) rt_log(" t%d=%u", i, r->tr_effects[i]);
        rt_log(" | out ch");
        for (uint32_t c = 0; c < ch; c++) rt_log(" %.0f", r->tr_chan[c]);
        rt_log(" | voices started %u stopped %u stopping %u paused %u, started without buffers %u | fmt", r->tr_state[0], r->tr_state[1], r->tr_state[2], r->tr_state[3], r->tr_empty);
        rt_log(" | splitter voices %u dests %u mixed %u maxvol %g", r->tr_sv, r->tr_sd, r->tr_st, r->tr_svol);
        r->tr_sv = r->tr_sd = r->tr_st = 0;
        r->tr_svol = 0;
        for (int i = 0; i < 8; i++) if (r->tr_fmt[i]) rt_log(" %d=%u", i, r->tr_fmt[i]);
        rt_log("\n");
        if ((r->frames / 200) % 10 == 0) {
            rt_log("[audio] sink %s ch %u map", r->sink_on ? "on" : "off", r->sink_channels);
            for (int c = 0; c < MAX_CHANNELS; c++) rt_log(" %d", r->sink_in[c]);
            rt_log("\n");
            for (uint32_t i = 0; i < r->nspl; i++) {
                if (r->spl[i].first < 0) continue;
                rt_log("[audio]   splitter %u:", i);
                for (int32_t d = r->spl[i].first, k = 0; d >= 0 && k < 24; d = r->sdst[d].next, k++) {
                    SplitDest *sd = &r->sdst[d];
                    float mx = 0;
                    for (int j = 0; j < MAX_MIX; j++) if (sd->mix[j] > mx) mx = sd->mix[j];
                    rt_log(" [%d: in_use %d mix %d vol<=%g]", d, sd->in_use, sd->mix_id, mx);
                }
                rt_log("\n");
            }
            for (uint32_t i = 0; i < r->nmix; i++) {
                Mix *m = &r->mixes[i];
                if (!m->in_use) continue;
                rt_log("[audio]   mix %u: vol %g bufs %d at %d dest %d splitter %d, voices %u peak %.0f\n", i, m->volume,
                        m->buffer_count, m->buffer_offset, m->dest, m->splitter, m->tr_voices, m->tr_peak);
            }
        }
        for (uint32_t i = 0; i < r->nmix; i++) r->mixes[i].tr_peak = 0, r->mixes[i].tr_voices = 0;
        memset(r->tr_chan, 0, sizeof r->tr_chan);
        memset(r->tr_fmt, 0, sizeof r->tr_fmt);
        memset(r->tr_state, 0, sizeof r->tr_state);
        r->tr_empty = 0;
        r->tr_live = r->tr_starved = r->tr_loud = r->tr_clip = 0;
        r->tr_peak = 0;
    }
    if (!r->sink || r->sink_open_ch != ch) {
        r->sink = sink_open(r->sample_rate, ch);
        r->sink_open_ch = ch;
    }
    sink_put(r->sink, r->out, n);
}

static void *render_thread(void *arg) {
    Renderer *r = arg;
    // Every ten seconds: frames rendered and the time they took, to tell a slow mix from a
    // starved thread when the sink runs dry.
    uint64_t report = pal_now_ns() + 10000000000ull, spent = 0;
    uint32_t made = 0;
    for (;;) {
        pthread_mutex_lock(&r->lock);
        int go = r->started && (!r->sink || sink_queued(r->sink) < QUEUE_FRAMES * r->sample_count);
        if (go) {
            uint64_t t = pal_now_ns();
            render_frame(r);
            spent += pal_now_ns() - t;
            made++;
            r->frames++;
        }
        pthread_mutex_unlock(&r->lock);
        if (pal_now_ns() >= report) {
            rt_log("[audio] rendered %u frames of %u samples in 10 s, %.2f ms each\n", made, r->sample_count,
                   made ? spent / 1e6 / made : 0.);
            report = pal_now_ns() + 10000000000ull;
            spent = made = 0;
        }
        if (go) {
            pthread_mutex_lock(&klock);
            event_signal(r->event);
            pthread_mutex_unlock(&klock);
        } else {
            pal_sleep_ns(1000000);
        }
    }
    return NULL;
}

// ---- updates ---------------------------------------------------------------------------------

// Each mix's depth: the longest route to the final mix, through a mix or a splitter's destinations (-1: none).
static void sort_mixes(Renderer *r) {
    for (uint32_t i = 0; i < r->nmix; i++) r->mixes[i].distance = -1, r->sorted[i] = i;
    if (r->nmix && r->mixes[0].in_use) r->mixes[0].distance = 0;
    for (uint32_t round = 0; round <= r->nmix; round++) {
        int changed = 0;
        for (uint32_t i = 1; i < r->nmix; i++) {
            Mix *m = &r->mixes[i];
            if (!m->in_use) continue;
            int32_t best = m->distance;
            if (m->dest != UNUSED_MIX) {
                if (m->dest >= 0 && (uint32_t)m->dest < r->nmix && r->mixes[m->dest].distance >= 0)
                    best = r->mixes[m->dest].distance + 1 > best ? r->mixes[m->dest].distance + 1 : best;
            } else {
                for (uint32_t pos = 0;; pos++) {
                    SplitDest *d = split_at(r, m->splitter, pos);
                    if (!d) break;
                    Mix *t = split_target(r, d);
                    if (t && t->distance >= 0 && t->distance + 1 > best) best = t->distance + 1;
                }
            }
            if (best > (int32_t)r->nmix) best = (int32_t)r->nmix;
            if (best != m->distance) m->distance = best, changed = 1;
        }
        if (!changed) break;
    }
    for (uint32_t i = 1; i < r->nmix; i++) { // insertion sort: farthest first, stable
        uint32_t id = r->sorted[i];
        uint32_t j = i;
        while (j > 0 && r->mixes[r->sorted[j - 1]].distance < r->mixes[id].distance) r->sorted[j] = r->sorted[j - 1], j--;
        r->sorted[j] = id;
    }
    int32_t off = 0;
    for (uint32_t i = 0; i < r->nmix; i++) {
        Mix *m = &r->mixes[r->sorted[i]];
        if (!m->in_use) continue;
        m->buffer_offset = off;
        off += m->buffer_count;
    }
}

// RequestUpdate(in) -> out, performance. With r->lock held.
static uint32_t update(Renderer *r, Buf in, Buf out) {
    const uint8_t *ip = (const uint8_t *)in.addr;
    if (in.size < HEADER) return AUDIO_INVALID_UPDATE_INFO;
    uint32_t h[16];
    memcpy(h, ip, sizeof h);
    // h: revision, behavior, memory pools, voices, voice resources, effects, mixes, sinks,
    // performance, splitters, render info, ..., total size (h[15])
    uint32_t rev = revision_num(r->revision);
    uint32_t pool_out = r->pools * 0x10, voice_out = r->voices * 0x10,
             effect_out = r->effects * (rev >= 9 ? 0x90u : 0x10u), sink_out = r->sinks * 0x20, perf_out = 0x10,
             behavior_out = 0xb0, info_out = rev >= 5 ? 0x10 : 0;
    uint64_t total = HEADER + (uint64_t)pool_out + voice_out + effect_out + sink_out + perf_out + behavior_out + info_out;
    if (out.size < total) rt_fatal("switch1: audren: update output buffer of %llu bytes, need %llu",
                                   (unsigned long long)out.size, (unsigned long long)total);
    if (h[2] != r->pools * 0x20) return AUDIO_INVALID_UPDATE_INFO;
    if (r->voices && h[3] % r->voices) return AUDIO_INVALID_UPDATE_INFO;
    uint32_t voice_stride = r->voices ? h[3] / r->voices : 0;
    if (r->voices && voice_stride != 0x170 && voice_stride != 0x188) return AUDIO_INVALID_UPDATE_INFO;
    uint64_t need_in = HEADER;
    for (int i = 1; i <= 10; i++) need_in += h[i];
    if (need_in > in.size) return AUDIO_INVALID_UPDATE_INFO;

    uint8_t *op = (uint8_t *)out.addr;
    memset(op, 0, total);
    const uint8_t *at = ip + HEADER + h[1];
    uint8_t *o = op + HEADER;

    // Memory pools {address, size, state, in use}: attach and detach requests always succeed.
    for (uint32_t i = 0; i < r->pools; i++) {
        uint32_t st = rd32(at + i * 0x20 + 0x10);
        if (st == 4) wr32(o + i * 0x10, 5);      // request attach -> attached
        else if (st == 2) wr32(o + i * 0x10, 3); // request detach -> detached
    }
    at += h[2];
    o += pool_out;

    // Voice channel resources {id, mix volumes, in use}.
    uint32_t nres = h[4] / 0x70;
    if (!r->res || nres > r->nres) {
        ChannelRes *n = calloc(nres ? nres : 1, sizeof *n);
        if (!n) rt_fatal("switch1: out of memory");
        if (r->res) memcpy(n, r->res, r->nres * sizeof *n);
        free(r->res);
        r->res = n;
        r->nres = nres;
    }
    for (uint32_t i = 0; i < nres; i++) {
        const uint8_t *p = at + (uint64_t)i * 0x70;
        uint32_t id = rd32(p);
        if (id >= r->nres) return AUDIO_INVALID_UPDATE_INFO;
        r->res[id].in_use = p[0x64];
        if (p[0x64]) memcpy(r->res[id].mix, p + 4, sizeof r->res[id].mix);
    }
    at += h[4];

    // Voices.
    int v2 = voice_stride == 0x188;
    uint32_t wb_off = v2 ? 0x78 : 0x60, flush_off = v2 ? 0x171 : 0x159, mix_off = v2 ? 0x70 : 0x58,
             res_off = v2 ? 0x158 : 0x140, src_off = v2 ? 0x60 : 0x48, flags_off = v2 ? 0x174 : 0x15c,
             bq_off = 0x24;
    for (uint32_t i = 0; i < r->voices; i++) {
        const uint8_t *p = at + (uint64_t)i * voice_stride;
        uint32_t id = rd32(p);
        uint8_t is_new = p[8], in_use = p[9], play = p[0xa];
        if (!in_use) continue;
        if (id >= r->voices) return AUDIO_INVALID_UPDATE_INFO;
        Voice *v = &r->voice[id];
        if (is_new) {
            memset(v, 0, sizeof *v);
            v->state = VS_STOPPED;
            v->is_new = 1;
            for (int w = 0; w < WAVE_BUFFERS; w++) v->wb[w].sent = 1; // empty slots are not buffers
        }
        v->in_use = 1;
        v->format = p[0xb];
        v->sample_rate = rd32(p + 0xc);
        v->channels = rd32(p + 0x18);
        if (v->channels > MAX_CHANNELS) return AUDIO_INVALID_UPDATE_INFO;
        v->pitch = rdf(p + 0x1c);
        v->volume = rdf(p + 0x20);
        v->mix_id = (int32_t)rd32(p + mix_off);
        v->splitter_id = rev >= 2 ? (int32_t)rd32(p + mix_off + 4) : UNUSED_SPLITTER;
        for (int c = 0; c < MAX_CHANNELS; c++) v->res[c] = rd32(p + res_off + c * 4);
        v->data_addr = rd64(p + src_off);
        v->data_size = rd64(p + src_off + 8);
        v->src_flags = (rev >= 5 ? p[flags_off] & 3u : 0);
        for (int b = 0; b < 2; b++) {
            const uint8_t *s = p + bq_off + b * (v2 ? 0x18 : 0xc);
            uint8_t en = s[0];
            float bb[3], aa[2];
            if (v2) {
                for (int k = 0; k < 3; k++) bb[k] = rdf(s + 4 + k * 4);
                for (int k = 0; k < 2; k++) aa[k] = rdf(s + 0x10 + k * 4);
            } else {
                for (int k = 0; k < 3; k++) {
                    int16_t x;
                    memcpy(&x, s + 2 + k * 2, 2);
                    bb[k] = (float)x / 16384.0f;
                }
                for (int k = 0; k < 2; k++) {
                    int16_t x;
                    memcpy(&x, s + 8 + k * 2, 2);
                    aa[k] = (float)x / 16384.0f;
                }
            }
            for (int c = 0; c < MAX_CHANNELS; c++) {
                Biquad *t = &v->bq[c][b];
                t->enabled = en;
                memcpy(t->b, bb, sizeof bb);
                memcpy(t->a, aa, sizeof aa);
            }
        }
        if (play == 0) v->state = VS_STARTED;
        else if (play == 1 && v->state != VS_STOPPED) v->state = VS_REQUEST_STOP;
        else if (play == 2) v->state = VS_PAUSED;
        if (p[flush_off]) v->flush = p[flush_off];
        for (int w = 0; w < WAVE_BUFFERS; w++) {
            const uint8_t *b = p + wb_off + w * 0x38;
            if (b[0x1a]) continue; // already sent
            WaveBuffer nb;
            nb.addr = rd64(b);
            nb.size = rd64(b + 8);
            memcpy(&nb.start, b + 0x10, 4);
            memcpy(&nb.end, b + 0x14, 4);
            nb.loop = b[0x18];
            nb.stream_ended = b[0x19];
            nb.ctx = rd64(b + 0x20);
            nb.ctx_size = rd64(b + 0x28);
            if (rev >= 8) {
                memcpy(&nb.loop_count, b + 0x1c, 4);
                nb.loop_start = rd32(b + 0x30);
                nb.loop_end = rd32(b + 0x34);
            } else {
                nb.loop_count = nb.loop ? -1 : 0;
                nb.loop_start = (uint32_t)nb.start;
                nb.loop_end = (uint32_t)nb.end;
            }
            nb.sent = 0;
            v->wb[w] = nb;
        }
        uint8_t *s = o + i * 0x10;
        if (!v->is_new) {
            memcpy(s, &v->played, 8);
            wr32(s + 8, v->consumed);
        }
    }
    for (uint32_t i = 0; i < r->voices; i++) r->voice[i].listed = 0;
    for (uint32_t k = 0; k < r->voices; k++) {
        const uint8_t *p = at + (uint64_t)k * voice_stride;
        if (p[9] && rd32(p) < r->voices) r->voice[rd32(p)].listed = 1;
    }
    for (uint32_t i = 0; i < r->voices; i++) // voices not in this update are not in use
        if (!r->voice[i].listed) r->voice[i].in_use = 0;
    at += h[3];
    o += voice_out;

    // Effects {type, new, enabled, ...}: reported used while enabled; not applied.
    uint32_t effect_in = r->effects ? h[5] / r->effects : 0;
    for (uint32_t i = 0; i < r->effects; i++) {
        const uint8_t *p = at + (uint64_t)i * effect_in;
        uint8_t *s = o + i * (rev >= 9 ? 0x90 : 0x10);
        if (p[1]) r->effect_enabled[i] = 2; // new
        if (!p[1]) r->effect_enabled[i] = p[2] ? 1 : 0;
        int used = r->started ? r->effect_enabled[i] != 0 : r->effect_enabled[i] == 2;
        s[0] = used ? 3 : 4; // used, removed
        if (i == 0) memset(r->tr_effects, 0, sizeof r->tr_effects);
        if (p[0] < 16 && p[2]) r->tr_effects[p[0]]++;
        if (p[0] && p[2] && !r->warned_effects) {
            r->warned_effects = 1;
            rt_log("theseus: switch1: audren: effects are not applied (first: type %u)\n", p[0]);
        }
    }
    o += effect_out;
    at += h[5];
    // Splitters: {'SNDH', infos, destinations}, then each info {'SNDI', id, rate, count, ids, 12 bytes unused} and each
    // destination {'SNDD', id, volumes[24], mix id, (biquads), in use, reset}.
    if (r->nspl && r->nsdst && h[9] >= 0x20) {
        uint32_t ninfo = rd32(at + 4), ndst = rd32(at + 8), off = 0x20;
        if (rd32(at) != 0x48444e53u) return AUDIO_INVALID_UPDATE_INFO;
        uint32_t dsz = rev >= 15 ? 0xa8 : rev >= 12 ? 0x90 : 0x70, in_off = rev >= 15 ? 0x9c : rev >= 12 ? 0x84 : 0x6c;
        for (uint32_t i = 0; i < ninfo && off + 0x1c <= h[9]; i++) {
            const uint8_t *p = at + off;
            uint32_t id = rd32(p + 4), count = rd32(p + 0xc);
            if (rd32(p) != 0x49444e53u || id >= r->nspl || count > r->nsdst || off + 0x1c + count * 4 > h[9]) break;
            SplitInfo *si = &r->spl[id];
            for (int32_t d = si->first; d >= 0;) {
                int32_t nx = r->sdst[d].next;
                r->sdst[d].next = -1;
                d = nx;
            }
            si->first = -1;
            si->count = 0;
            if (rev < 5 && count > r->nsdst / r->nspl) count = r->nsdst / r->nspl;
            int32_t prev = -1;
            for (uint32_t k = 0; k < count; k++) {
                uint32_t di = rd32(p + 0x10 + k * 4);
                if (di >= r->nsdst) break;
                r->sdst[di].next = -1;
                if (prev < 0) si->first = (int32_t)di;
                else r->sdst[prev].next = (int32_t)di;
                prev = (int32_t)di;
                si->count++;
            }
            off += 0x1c + rd32(p + 0xc) * 4;
        }
        for (uint32_t i = 0; i < ndst && off + dsz <= h[9]; i++, off += dsz) {
            const uint8_t *p = at + off;
            uint32_t id = rd32(p + 4);
            if (rd32(p) != 0x44444e53u || id >= r->nsdst) continue;
            SplitDest *d = &r->sdst[id];
            int now = p[in_off];
            d->mix_id = (int32_t)rd32(p + 0x68);
            memcpy(d->mix, p + 8, sizeof d->mix);
            if ((!d->in_use && now) || (rev >= 13 && p[in_off + 1])) memcpy(d->prev, d->mix, sizeof d->prev);
            d->in_use = now;
        }
    }
    at += h[9];

    // Mixes.
    {
        uint32_t count = r->nmix, skip = 0;
        if (rev >= 7) { // only the changed mixes, after a header of their count
            count = rd32(at + 4);
            if ((int32_t)count < 0 || count > 0x100) return AUDIO_INVALID_UPDATE_INFO;
            skip = 0x20;
        }
        if (skip + (uint64_t)count * 0x930 != h[6]) return AUDIO_INVALID_UPDATE_INFO;
        for (uint32_t i = 0; i < count; i++) {
            const uint8_t *p = at + skip + (uint64_t)i * 0x930;
            uint32_t id = rev >= 7 ? rd32(p + 0x10) : i;
            if (id >= r->nmix) return AUDIO_INVALID_UPDATE_INFO;
            Mix *m = &r->mixes[id];
            m->in_use = p[0xc];
            if (!m->in_use) continue;
            m->volume = rdf(p);
            m->buffer_count = (int32_t)rd32(p + 8);
            m->mix_id = (int32_t)id;
            if (m->buffer_count < 0 || m->buffer_count > MAX_MIX) return AUDIO_INVALID_UPDATE_INFO;
            memcpy(m->vol, p + 0x24, sizeof m->vol);
            m->dest = (int32_t)rd32(p + 0x924);
            m->splitter = rev >= 2 ? (int32_t)rd32(p + 0x928) : UNUSED_SPLITTER;
        }
        sort_mixes(r);
        uint32_t used = 0;
        for (uint32_t i = 0; i < r->nmix; i++) used += r->mixes[i].in_use ? r->mixes[i].buffer_count : 0;
        if (used > r->mix_buffers) return AUDIO_INVALID_UPDATE_INFO;
        at += h[6];
    }

    // Sinks: the first device sink is the output.
    {
        int found = 0;
        uint32_t stride = r->sinks ? h[7] / r->sinks : 0;
        for (uint32_t i = 0; i < r->sinks && stride >= 0x140; i++) {
            const uint8_t *p = at + (uint64_t)i * stride;
            if (p[0] != 1 || !p[1] || found) continue; // device sink, in use
            uint32_t n = rd32(p + 0x120);
            if (n == 0 || n > MAX_CHANNELS) return AUDIO_INVALID_UPDATE_INFO;
            r->sink_channels = n;
            memcpy(r->sink_in, p + 0x124, MAX_CHANNELS);
            r->sink_on = found = 1;
        }
        if (!found) r->sink_on = 0;
    }
    o += sink_out;
    wr32(o, 0); // performance: no history
    o += perf_out;
    o += behavior_out; // no errors
    if (info_out) memcpy(o, &r->frames, 8);

    uint32_t oh[16] = {0};
    oh[0] = r->revision;
    oh[1] = behavior_out;
    oh[2] = pool_out;
    oh[3] = voice_out;
    oh[5] = effect_out;
    oh[7] = sink_out;
    oh[8] = perf_out;
    oh[10] = info_out;
    oh[15] = (uint32_t)total;
    memcpy(op, oh, sizeof oh);
    return 0;
}

static void renderer_handle(SObj *self, Req *rq) {
    Renderer *r = self->state;
    switch (rq->cmd) {
    case 0: // GetSampleRate
        out_u32(rq, r->sample_rate);
        return;
    case 1: // GetSampleCount
        out_u32(rq, r->sample_count);
        return;
    case 2: // GetMixBufferCount
        out_u32(rq, r->mix_buffers);
        return;
    case 3: // GetState: 0 started, 1 stopped
        out_u32(rq, r->started ? 0 : 1);
        return;
    case 4:    // RequestUpdate A -> B out, B performance
    case 10: { // RequestUpdateAuto
        pthread_mutex_lock(&r->lock);
        rq->rc = update(r, buf_in(rq, 0), buf_out(rq, 0));
        pthread_mutex_unlock(&r->lock);
        return;
    }
    case 5: // Start
    case 6: // Stop
        pthread_mutex_lock(&r->lock);
        r->started = rq->cmd == 5;
        pthread_mutex_unlock(&r->lock);
        return;
    case 7: // QuerySystemEvent
        out_copy_handle(rq, handle_open(r->event));
        return;
    case 8: // SetRenderingTimeLimit(percent)
        r->time_limit = in_u32(rq, 0);
        return;
    case 9: // GetRenderingTimeLimit
        out_u32(rq, r->time_limit);
        return;
    case 12: // SetVoiceDropParameter(float)
        r->voice_drop = in_u32(rq, 0);
        return;
    case 13: // GetVoiceDropParameter
        out_u32(rq, r->voice_drop);
        return;
    }
    unknown_cmd(self, rq);
}

// ---- the audio device --------------------------------------------------------------------------

static const char *const device_names[] = {"AudioStereoJackOutput", "AudioBuiltInSpeakerOutput", "AudioTvOutput"};
enum { DEVICE_NAME = 0x100 };

static KObj *device_event;
static float device_volume = 1.0f;

static void device_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0:   // ListAudioDeviceName -> B names, count
    case 6:   // ListAudioDeviceNameAuto
    case 14: { // ListAudioOutputDeviceName
        Buf b = buf_out(r, 0);
        uint32_t n = 0;
        for (; n < 3 && (n + 1) * DEVICE_NAME <= b.size; n++) {
            memset((void *)(b.addr + n * DEVICE_NAME), 0, DEVICE_NAME);
            memcpy((void *)(b.addr + n * DEVICE_NAME), device_names[n], strlen(device_names[n]));
        }
        out_u32(r, n);
        return;
    }
    case 1: // SetAudioDeviceOutputVolume(volume) A name
    case 7:
        memcpy(&device_volume, r->in, 4);
        return;
    case 2: // GetAudioDeviceOutputVolume A name -> volume
    case 8: {
        uint32_t v;
        memcpy(&v, &device_volume, 4);
        out_u32(r, v);
        return;
    }
    case 3:    // GetActiveAudioDeviceName -> B name
    case 10:   // GetActiveAudioDeviceNameAuto
    case 13: { // GetActiveAudioOutputDeviceName
        Buf b = buf_out(r, 0);
        if (b.size >= DEVICE_NAME) {
            memset((void *)b.addr, 0, DEVICE_NAME);
            memcpy((void *)b.addr, "AudioTvOutput", 13);
        }
        return;
    }
    case 4:  // QueryAudioDeviceSystemEvent
    case 11: // QueryAudioDeviceInputEvent
    case 12: // QueryAudioDeviceOutputEvent
        pthread_mutex_lock(&klock);
        if (!device_event) device_event = event_new("audio device");
        if (r->cmd == 4) event_signal(device_event);
        pthread_mutex_unlock(&klock);
        out_copy_handle(r, handle_open(device_event));
        return;
    case 5: // GetActiveChannelCount: stereo
        out_u32(r, 2);
        return;
    case 17: // AcquireAudioOutputDeviceNotification(...) -> event
        pthread_mutex_lock(&klock);
        if (!device_event) device_event = event_new("audio device");
        pthread_mutex_unlock(&klock);
        out_copy_handle(r, handle_open(device_event));
        return;
    case 18: // ReleaseAudioOutputDeviceNotification
    case 19: // SetAudioDeviceOutputVolumeAutoTuneEnabled
        return;
    case 20: // IsAudioDeviceOutputVolumeAutoTuneEnabled
        out_reserve(r, 1);
        return;
    }
    unknown_cmd(self, r);
}

// ---- the manager -----------------------------------------------------------------------------

// AudioRendererParameter: sample rate, sample count, mixes, sub mixes, voices, sinks, effects,
// performance frames, voice drop, -, rendering device, execution mode, splitter infos, splitter
// destinations, external context size, revision.
static uint64_t work_buffer_size(const uint8_t *p) {
    uint32_t w[13];
    memcpy(w, p, sizeof w);
    uint64_t mixes = w[2] + w[3] + 1, size = 0x4000;
    size += (uint64_t)w[1] * (w[2] + 6) * 4 * 2;            // mix buffers
    size += (uint64_t)w[4] * (0x200 + 0x100 * 6);           // voices and their channel states
    size += (uint64_t)w[4] * WAVE_BUFFERS * 0x40 + w[6] * 0x40; // memory pools
    size += mixes * (0x940 + mixes * 4) + (uint64_t)w[6] * 0x800 + (uint64_t)w[5] * 0x200;
    size += (uint64_t)w[9] * 0x40 + (uint64_t)(int32_t)w[10] * 0xe0;
    size += (uint64_t)(w[7] + 1) * 0x1000;                   // performance frames
    return (size + 0xfff) & ~0xfffull;
}

static void manager_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // OpenAudioRenderer(parameter, transfer memory size, aruid) handles: tmem, process
        const uint8_t *p = r->in;
        Renderer *ren = calloc(1, sizeof *ren);
        if (!ren) rt_fatal("switch1: out of memory");
        pthread_mutex_init(&ren->lock, NULL);
        uint32_t w[13];
        memcpy(w, p, sizeof w);
        ren->sample_rate = w[0];
        ren->sample_count = w[1];
        ren->mix_buffers = w[2];
        ren->voices = w[4];
        ren->sinks = w[5];
        ren->effects = w[6];
        ren->splitter_infos = w[9];
        ren->nspl = w[9];
        ren->nsdst = (int32_t)w[10] > 0 ? w[10] : 0;
        ren->spl = calloc(ren->nspl ? ren->nspl : 1, sizeof(SplitInfo));
        ren->sdst = calloc(ren->nsdst ? ren->nsdst : 1, sizeof(SplitDest));
        if (!ren->spl || !ren->sdst) rt_fatal("switch1: out of memory");
        for (uint32_t i = 0; i < ren->nspl; i++) ren->spl[i].first = -1;
        for (uint32_t i = 0; i < ren->nsdst; i++) ren->sdst[i].next = -1, ren->sdst[i].mix_id = UNUSED_MIX;
        ren->revision = w[12];
        ren->pools = ren->effects + ren->voices * WAVE_BUFFERS;
        ren->time_limit = 100;
        ren->voice_drop = 0x3f800000; // 1.0f
        ren->trace = getenv("THESEUS_TRACE_AUDIO") != NULL;
        if (!ren->sample_rate || !ren->sample_count) rt_fatal("switch1: audren: sample rate %u, count %u", w[0], w[1]);
        if (p[0x23]) rt_fatal("switch1: audren: manual execution mode is not implemented");
        ren->voice = calloc(ren->voices ? ren->voices : 1, sizeof(Voice));
        ren->effect_enabled = calloc(ren->effects ? ren->effects : 1, 1);
        if (!ren->voice || !ren->effect_enabled) rt_fatal("switch1: out of memory");
        ren->nmix = w[3] + 1;
        if (ren->sample_count > 1024 || ren->mix_buffers == 0 || ren->mix_buffers > 0x100)
            rt_fatal("switch1: audren: sample count %u, mix buffers %u", ren->sample_count, ren->mix_buffers);
        ren->mixes = calloc(ren->nmix, sizeof(Mix));
        ren->sorted = calloc(ren->nmix, sizeof(uint32_t));
        ren->mixbuf = calloc((size_t)ren->mix_buffers * ren->sample_count, sizeof(float));
        ren->tmp = calloc((size_t)MAX_CHANNELS * TEMP + 8, sizeof(int16_t));
        ren->out = calloc((size_t)MAX_CHANNELS * ren->sample_count, sizeof(int16_t));
        ren->scratch = calloc((size_t)MAX_CHANNELS * ren->sample_count, sizeof(float));
        if (!ren->mixes || !ren->sorted || !ren->mixbuf || !ren->tmp || !ren->out || !ren->scratch) rt_fatal("switch1: out of memory");
        ren->event = event_new("audren frame");
        pthread_t t;
        if (pthread_create(&t, NULL, render_thread, ren) != 0) rt_fatal("switch1: audren: cannot start the render thread");
        pthread_detach(t);
        out_object(r, sobj_new("audren:IAudioRenderer", renderer_handle, ren));
        return;
    }
    case 1: // GetWorkBufferSize(parameter)
        out_u64(r, work_buffer_size(r->in));
        return;
    case 2: // GetAudioDeviceService(aruid)
    case 4: // GetAudioDeviceServiceWithRevisionInfo(revision, aruid)
        out_object(r, sobj_new("audren:IAudioDevice", device_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_audren_open(void) { return sobj_new("audren:u", manager_handle, NULL); }
