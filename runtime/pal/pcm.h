// A bounded stereo queue per source. The device pulls at 48 kHz. Retain the
// fractional source position across blocks so 32 kHz streams do not drift.
#pragma once
#include <stdint.h>

enum { PCM_RATE = 48000, PCM_CAPACITY = 16384, PCM_BLOCK = 256 };
typedef struct Pcm {
    struct Pcm *next;
    uint32_t rate, channels, head, count, phase;
    uint32_t short_blocks, low; // the device thread's underrun count, for its log
    int32_t stereo[PCM_CAPACITY][2];
} Pcm;

static int pcm_push(Pcm *s, const int16_t *in, uint32_t n) {
    if (n > PCM_CAPACITY - s->count) return 0;
    for (uint32_t i = 0; i < n; i++, in += s->channels) {
        int32_t *pair = s->stereo[(s->head + s->count++) % PCM_CAPACITY];
        pair[0] = in[0];
        pair[1] = s->channels == 1 ? in[0] : in[1];
        if (s->channels == 6) {
            // Front L/R, center, LFE, surround L/R. Fold center and surrounds
            // into the fronts at -3 dB. Leave the dedicated LFE channel out.
            for (int c = 0; c < 2; c++) pair[c] += (in[2] + in[4 + c]) * 23170 / 32768;
        }
    }
    return 1;
}

static void pcm_mix(Pcm *streams, int16_t *out, uint32_t frames) {
    for (uint32_t i = 0; i < frames; i++) {
        int64_t mix[2] = {0};
        for (Pcm *s = streams; s; s = s->next) {
            if (!s->count) continue;
            int32_t *a = s->stereo[s->head];
            int32_t *b = s->count == 1 ? a : s->stereo[(s->head + 1) % PCM_CAPACITY];
            for (int c = 0; c < 2; c++)
                mix[c] += a[c] + (int64_t)(b[c] - a[c]) * s->phase / PCM_RATE;
            s->phase += s->rate;
            if (s->phase >= PCM_RATE) {
                s->phase -= PCM_RATE;
                s->head = (s->head + 1) % PCM_CAPACITY;
                s->count--;
            }
        }
        for (int c = 0; c < 2; c++)
            *out++ = mix[c] > INT16_MAX ? INT16_MAX : mix[c] < INT16_MIN ? INT16_MIN : (int16_t)mix[c];
    }
}
