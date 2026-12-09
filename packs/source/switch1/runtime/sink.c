// The audio output the audio services play through: interleaved 16-bit frames, queued on an
// output device. Without a device (headless, or none found) the sink is timed: it takes samples
// and discards them at the rate a device would, so the title sees the same pacing.
#define _GNU_SOURCE
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void *switch1_audio_open(uint32_t rate, uint32_t channels);
void switch1_audio_put(void *stream, const int16_t *samples, uint32_t frames, uint32_t channels);
uint32_t switch1_audio_queued(void *stream);

struct Sink {
    void *stream; // NULL: timed
    uint32_t rate, channels;
    uint64_t pushed;      // frames put
    uint64_t start_ns;    // timed: when the first frame was put
    FILE *dump;           // THESEUS_AUDIO: the frames as raw 16-bit samples
};

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

Sink *sink_open(uint32_t rate, uint32_t channels) {
    Sink *s = calloc(1, sizeof *s);
    if (!s) rt_fatal("switch1: out of memory");
    s->rate = rate;
    s->channels = channels;
    s->stream = switch1_audio_open(rate, channels);
    const char *dump = getenv("THESEUS_AUDIO");
    if (dump && *dump) {
        static int n;
        char path[512];
        snprintf(path, sizeof path, "%s.%d.%uhz.%uch.s16", dump, n++, rate, channels);
        s->dump = fopen(path, "wb");
        if (!s->dump) rt_fatal("switch1: audio: cannot write %s", path);
    }
    return s;
}

void sink_put(Sink *s, const int16_t *samples, uint32_t frames) {
    if (!frames) return;
    if (s->dump) {
        fwrite(samples, 2 * s->channels, frames, s->dump);
        fflush(s->dump);
    }
    if (s->stream) {
        switch1_audio_put(s->stream, samples, frames, s->channels);
    } else if (!s->pushed) {
        s->start_ns = now_ns();
    }
    s->pushed += frames;
}

uint32_t sink_queued(Sink *s) {
    if (s->stream) return switch1_audio_queued(s->stream);
    if (!s->pushed) return 0;
    uint64_t played = (now_ns() - s->start_ns) * s->rate / 1000000000ull;
    if (played >= s->pushed) { // ran dry: the clock restarts with the next put
        s->pushed = 0;
        return 0;
    }
    return (uint32_t)(s->pushed - played);
}
