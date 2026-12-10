// "hwopus": the hardware Opus decoder. libopus (loaded when the first decoder opens) decodes; a
// packet reaches the service as {size (big endian), final range (big endian), Opus data}, and
// the PCM goes back as interleaved signed 16 bit samples. The work buffer a title allocates for
// a decoder is only sized, never used: the decoder state lives in the host.
// Service layout follows Eden's `hle/service/audio/hardware_opus_decoder*` and
// `audio_core/opus/` (THIRD_PARTY.md).
#define _GNU_SOURCE
#include "horizon.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RC_OPUS_BUFFER_TOO_SMALL 0x1b6f // module 111 (audio opus)
#define RC_OPUS_INPUT_TOO_SMALL 0x1d6f
#define RC_OPUS_INVALID_PARAMS 0x3a6f
#define RC_OPUS_DECODE_FAILED 0x426f
#define OPUS_RESET_STATE 4028
#define MAX_FRAME 5760 // samples per channel at 48 kHz

typedef struct {
    void *lib;
    void *(*create)(int32_t rate, int channels, int *err);
    void *(*ms_create)(int32_t rate, int channels, int streams, int coupled, const unsigned char *map, int *err);
    int (*decode)(void *dec, const unsigned char *data, int32_t len, int16_t *pcm, int frame, int fec);
    int (*ms_decode)(void *dec, const unsigned char *data, int32_t len, int16_t *pcm, int frame, int fec);
    int (*ctl)(void *dec, int request, ...);
    int (*ms_ctl)(void *dec, int request, ...);
    int tried;
} Opus;
static Opus opus;

static int opus_load(void) {
    if (opus.tried) return opus.lib != NULL;
    opus.tried = 1;
    opus.lib = dlopen("libopus.so.0", RTLD_NOW);
    if (!opus.lib) {
        fprintf(stderr, "switch1: hwopus: libopus is not installed; Opus audio will be silent\n");
        return 0;
    }
    opus.create = dlsym(opus.lib, "opus_decoder_create");
    opus.ms_create = dlsym(opus.lib, "opus_multistream_decoder_create");
    opus.decode = dlsym(opus.lib, "opus_decode");
    opus.ms_decode = dlsym(opus.lib, "opus_multistream_decode");
    opus.ctl = dlsym(opus.lib, "opus_decoder_ctl");
    opus.ms_ctl = dlsym(opus.lib, "opus_multistream_decoder_ctl");
    if (!opus.create || !opus.ms_create || !opus.decode || !opus.ms_decode || !opus.ctl || !opus.ms_ctl) {
        fprintf(stderr, "switch1: hwopus: libopus lacks a function; Opus audio will be silent\n");
        opus.lib = NULL;
    }
    return opus.lib != NULL;
}

typedef struct {
    void *dec; // NULL when libopus is missing: packets decode to silence
    int multi;
    uint32_t rate, channels;
    uint32_t frame; // samples per channel a packet can hold at this rate
} Decoder;

static int valid_rate(uint32_t r) { return r == 8000 || r == 12000 || r == 16000 || r == 24000 || r == 48000; }

static uint32_t work_size(uint32_t channels, uint32_t rate, int large, uint32_t streams) {
    uint32_t frame = large ? 5760 : 1920;
    uint32_t pcm = (frame * channels / (48000 / rate) + 63) & ~63u;
    uint32_t state = streams ? 0x2000 * streams + 0x600 * channels : 0x3000 + 0x2000 * channels;
    return state + (streams ? (1500 * streams + 63) & ~63u : 0) + pcm + 0x600;
}

static void decoder_handle(SObj *self, Req *r) {
    Decoder *d = self->state;
    uint32_t perf = 0, reset = 0;
    switch (r->cmd) {
    case 1: // SetContext
    case 3: // SetContextForMultiStream
        return;
    case 0: // DecodeInterleavedOld
    case 2: // ...ForMultiStreamOld
        break;
    case 4: // ...WithPerfOld
    case 5:
        perf = 1;
        break;
    case 6: // ...WithPerfAndResetOld
    case 7:
    case 8: // DecodeInterleaved
    case 9:
        perf = 1;
        reset = r->in_size >= 1 && r->in[0];
        break;
    default:
        unknown_cmd(self, r);
    }
    Buf in = buf_in(r, 0), out = buf_out(r, 0);
    if (in.size <= 8) {
        r->rc = RC_OPUS_INPUT_TOO_SMALL;
        return;
    }
    const uint8_t *p = (const uint8_t *)in.addr;
    uint32_t size = (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
    if (size + 8ull > in.size) {
        r->rc = RC_OPUS_BUFFER_TOO_SMALL;
        return;
    }
    int samples = 0;
    int16_t *pcm = malloc((size_t)MAX_FRAME * d->channels * sizeof(int16_t));
    if (!pcm) rt_fatal("switch1: out of memory");
    if (d->dec) {
        if (reset) {
            if (d->multi) opus.ms_ctl(d->dec, OPUS_RESET_STATE);
            else opus.ctl(d->dec, OPUS_RESET_STATE);
        }
        int n = d->multi ? opus.ms_decode(d->dec, p + 8, (int32_t)size, pcm, (int)d->frame, 0)
                         : opus.decode(d->dec, p + 8, (int32_t)size, pcm, (int)d->frame, 0);
        if (n < 0) {
            if (getenv("THESEUS_TRACE_AUDIO")) fprintf(stderr, "[opus] decode of %u bytes failed (%d)\n", size, n);
            free(pcm);
            r->rc = RC_OPUS_DECODE_FAILED;
            return;
        }
        samples = n;
    } else {
        samples = (int)(d->frame < 960 ? d->frame : 960);
        memset(pcm, 0, (size_t)samples * d->channels * sizeof(int16_t));
    }
    size_t bytes = (size_t)samples * d->channels * sizeof(int16_t);
    if (bytes > out.size) {
        free(pcm);
        r->rc = RC_OPUS_BUFFER_TOO_SMALL;
        return;
    }
    if (getenv("THESEUS_TRACE_AUDIO")) {
        static unsigned count;
        int pk = 0;
        for (int i = 0; i < samples * (int)d->channels; i++) pk = abs(pcm[i]) > pk ? abs(pcm[i]) : pk;
        if (count++ % 200 == 0) fprintf(stderr, "[opus] decode %u: %u bytes -> %d samples, %u ch, %u Hz, peak %d\n", count, size, samples, d->channels, d->rate, pk);
    }
    memcpy((void *)out.addr, pcm, bytes);
    free(pcm);
    out_u32(r, size + 8);
    out_u32(r, (uint32_t)samples);
    if (perf) out_u64(r, 0);
}

static SObj *decoder_new(uint32_t rate, uint32_t channels, uint32_t streams, uint32_t coupled, const uint8_t *map, int large) {
    Decoder *d = calloc(1, sizeof *d);
    if (!d) rt_fatal("switch1: out of memory");
    d->rate = rate;
    d->channels = channels;
    d->multi = map != NULL;
    d->frame = (large ? 5760 : 1920) / (48000 / rate);
    if (d->frame > MAX_FRAME) d->frame = MAX_FRAME;
    if (opus_load()) {
        int err = 0;
        d->dec = map ? opus.ms_create((int32_t)rate, (int)channels, (int)streams, (int)coupled, map, &err)
                     : opus.create((int32_t)rate, (int)channels, &err);
        if (!d->dec) fprintf(stderr, "switch1: hwopus: libopus refused the decoder (%d)\n", err);
    }
    if (getenv("THESEUS_TRACE_AUDIO")) fprintf(stderr, "[opus] decoder opened: %u Hz, %u ch, %s\n", rate, channels, map ? "multistream" : "single");
    return sobj_new("hwopus:IHardwareOpusDecoder", decoder_handle, d);
}

static void manager_handle(SObj *self, Req *r) {
    uint32_t rate, channels;
    switch (r->cmd) {
    case 0:   // OpenHardwareOpusDecoder(params {rate, channels}, tmem size, tmem handle)
    case 4: { // OpenHardwareOpusDecoderEx(params {rate, channels, large frame}, ...)
        rate = in_u32(r, 0);
        channels = in_u32(r, 4);
        int large = r->cmd == 4 && r->in[8];
        if (!valid_rate(rate) || channels < 1 || channels > 2) {
            r->rc = RC_OPUS_INVALID_PARAMS;
            return;
        }
        out_object(r, decoder_new(rate, channels, 0, 0, NULL, large));
        return;
    }
    case 1:   // GetWorkBufferSize(params)
    case 5:   // ...Ex
    case 8: { // ...ExEx
        rate = in_u32(r, 0);
        channels = in_u32(r, 4);
        int large = r->cmd != 1 && r->in[8];
        if (!valid_rate(rate) || channels < 1 || channels > 2) {
            r->rc = RC_OPUS_INVALID_PARAMS;
            return;
        }
        out_u32(r, work_size(channels, rate, large, 0));
        return;
    }
    case 2:   // OpenHardwareOpusDecoderForMultiStream(params by pointer, tmem size, tmem handle)
    case 6: { // ...Ex
        Buf b = buf_in(r, 0);
        const uint8_t *q = (const uint8_t *)b.addr;
        int ex = r->cmd == 6;
        if (b.size < (ex ? 0x118u : 0x110u)) rt_fatal("switch1: hwopus: multistream parameters of %llu bytes", (unsigned long long)b.size);
        uint32_t v[4];
        memcpy(v, q, 16);
        if (!valid_rate(v[0]) || v[1] < 1 || v[1] > 255 || v[2] < 1 || v[3] > v[2]) {
            r->rc = RC_OPUS_INVALID_PARAMS;
            return;
        }
        out_object(r, decoder_new(v[0], v[1], v[2], v[3], q + (ex ? 0x18 : 0x10), ex && q[0x10]));
        return;
    }
    case 3:   // GetWorkBufferSizeForMultiStream(params by pointer)
    case 7:   // ...Ex
    case 9: { // ...ExEx
        Buf b = buf_in(r, 0);
        uint32_t v[4];
        if (b.size < 16) rt_fatal("switch1: hwopus: multistream parameters of %llu bytes", (unsigned long long)b.size);
        memcpy(v, (const void *)b.addr, 16);
        int large = r->cmd != 3 && ((const uint8_t *)b.addr)[0x10];
        out_u32(r, work_size(v[1], v[0], large, v[2]));
        return;
    }
    }
    unknown_cmd(self, r);
}

SObj *srv_hwopus_open(void) { return sobj_new("hwopus", manager_handle, NULL); }
