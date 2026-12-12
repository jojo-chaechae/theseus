// "audout:u": plain PCM output. A title appends buffers of interleaved 16-bit samples, each
// named by a tag, and gets them back as released once played. The samples go to the audio sink
// (sink.c) as it drains, so the title is paced by the output device; a buffer is released when
// the sink has played its last frame.
#define _GNU_SOURCE // clock_nanosleep
#include "horizon.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    AUDOUT_INVALID_SAMPLE_RATE = 0x699, // audio (153): invalid sample rate (3)
    AUDOUT_INVALID_CHANNELS = 0x1499,   // audio (153): invalid channel count (10)
    RATE = 48000,
    PCM16 = 2,         // sample format
    NAME = 0x100,      // AudioOutDeviceName
    MAX_BUFFERS = 32,  // appended and not yet released
    TICK_NS = 2000000, // the playback thread's period
    QUEUE_FRAMES = 5760, // frames kept queued in the sink (120 ms)
    CHUNK_FRAMES = 480,  // frames put at a time
};

typedef struct {
    uint64_t tag, frames; // frames: samples per channel
    const int16_t *data;
    uint64_t put;  // frames given to the sink
    uint64_t end;  // the sink's put total at the buffer's last frame, once all of it is put
} Pending;

typedef struct {
    pthread_mutex_t lock;
    uint32_t channels;
    int started;
    float volume;
    Pending pending[MAX_BUFFERS]; // oldest first
    int npending;
    uint64_t released[MAX_BUFFERS];
    int nreleased;
    uint64_t put_total; // frames given to the sink since the start
    uint64_t played;    // frames played since the start
    Sink *sink;
    KObj *event;
} Out;

static void *play_thread(void *arg) {
    Out *o = arg;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    int16_t chunk[CHUNK_FRAMES * 6];
    for (;;) {
        next.tv_nsec += TICK_NS;
        while (next.tv_nsec >= 1000000000) next.tv_nsec -= 1000000000, next.tv_sec++;
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        int released = 0;
        pthread_mutex_lock(&o->lock);
        if (o->started) {
            uint32_t queued = sink_queued(o->sink);
            for (int i = 0; i < o->npending && queued < QUEUE_FRAMES; i++) {
                Pending *p = &o->pending[i];
                while (p->put < p->frames && queued < QUEUE_FRAMES) {
                    uint64_t n = p->frames - p->put < CHUNK_FRAMES ? p->frames - p->put : CHUNK_FRAMES;
                    const int16_t *src = p->data + p->put * o->channels;
                    for (uint64_t k = 0; k < n * o->channels; k++) {
                        float v = (float)src[k] * o->volume;
                        chunk[k] = v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : (int16_t)v;
                    }
                    sink_put(o->sink, chunk, (uint32_t)n);
                    p->put += n;
                    o->put_total += n;
                    queued += (uint32_t)n;
                    if (p->put == p->frames) p->end = o->put_total;
                }
            }
            uint64_t left = sink_queued(o->sink);
            o->played = o->put_total - left;
            while (o->npending && o->pending[0].put == o->pending[0].frames && o->pending[0].end <= o->played) {
                if (o->nreleased == MAX_BUFFERS) rt_fatal("switch1: audout: more than %d released buffers", MAX_BUFFERS);
                o->released[o->nreleased++] = o->pending[0].tag;
                memmove(o->pending, o->pending + 1, (size_t)(--o->npending) * sizeof *o->pending);
                released = 1;
            }
        }
        pthread_mutex_unlock(&o->lock);
        if (released) {
            pthread_mutex_lock(&klock);
            event_signal(o->event);
            pthread_mutex_unlock(&klock);
        }
    }
    return NULL;
}

// AudioOutBuffer: next, sample data address, capacity, data size, data offset.
static void append(Out *o, Req *r) {
    Buf b = buf_in(r, 0);
    if (b.size < 0x28) rt_fatal("switch1: audout: an appended buffer descriptor of %llu bytes", (unsigned long long)b.size);
    uint64_t d[5];
    memcpy(d, (const void *)b.addr, sizeof d);
    uint64_t tag = in_u64(r, 0);
    pthread_mutex_lock(&o->lock);
    if (o->npending == MAX_BUFFERS) rt_fatal("switch1: audout: more than %d buffers appended", MAX_BUFFERS);
    o->pending[o->npending++] = (Pending){
        .tag = tag, .frames = d[3] / (PCM16 * o->channels), .data = (const int16_t *)(d[1] + d[4])};
    pthread_mutex_unlock(&o->lock);
}

// Releases every appended buffer, with o->lock held; returns whether there was any. Frames
// already in the sink still play.
static int release_all(Out *o) {
    int any = o->npending > 0;
    for (int i = 0; i < o->npending; i++) {
        if (o->nreleased == MAX_BUFFERS) rt_fatal("switch1: audout: more than %d released buffers", MAX_BUFFERS);
        o->released[o->nreleased++] = o->pending[i].tag;
    }
    o->npending = 0;
    return any;
}

static void signal_released(Out *o) {
    pthread_mutex_lock(&klock);
    event_signal(o->event);
    pthread_mutex_unlock(&klock);
}

static void out_handle(SObj *self, Req *r) {
    Out *o = self->state;
    switch (r->cmd) {
    case 0: // GetAudioOutState: 0 started, 1 stopped
        out_u32(r, o->started ? 0 : 1);
        return;
    case 1: // Start
        pthread_mutex_lock(&o->lock);
        o->started = 1;
        pthread_mutex_unlock(&o->lock);
        return;
    case 2: // Stop: what is still appended is released, played or not
        pthread_mutex_lock(&o->lock);
        o->started = 0;
        int any = release_all(o);
        pthread_mutex_unlock(&o->lock);
        if (any) signal_released(o);
        return;
    case 3: // AppendAudioOutBuffer(tag) A buffer
    case 7: // AppendAudioOutBufferAuto
        append(o, r);
        return;
    case 4: // RegisterBufferEvent
        out_copy_handle(r, handle_open(o->event));
        return;
    case 5:   // GetReleasedAudioOutBuffers -> B tags, count
    case 8: { // GetReleasedAudioOutBuffersAuto
        Buf b = buf_out(r, 0);
        pthread_mutex_lock(&o->lock);
        uint32_t n = (uint32_t)(b.size / 8) < (uint32_t)o->nreleased ? (uint32_t)(b.size / 8) : (uint32_t)o->nreleased;
        // Entries past the count are 0: the SDK takes the first tag without checking the count.
        memset((void *)b.addr, 0, b.size);
        memcpy((void *)b.addr, o->released, n * 8);
        memmove(o->released, o->released + n, (size_t)(o->nreleased - (int)n) * 8);
        o->nreleased -= (int)n;
        pthread_mutex_unlock(&o->lock);
        out_u32(r, n);
        return;
    }
    case 6: { // ContainsAudioOutBuffer(tag) -> bool
        uint64_t tag = in_u64(r, 0);
        int found = 0;
        pthread_mutex_lock(&o->lock);
        for (int i = 0; i < o->npending; i++) found |= o->pending[i].tag == tag;
        for (int i = 0; i < o->nreleased; i++) found |= o->released[i] == tag;
        pthread_mutex_unlock(&o->lock);
        out_u32(r, (uint32_t)found);
        return;
    }
    case 9: // GetAudioOutBufferCount
        pthread_mutex_lock(&o->lock);
        out_u32(r, (uint32_t)(o->npending + o->nreleased));
        pthread_mutex_unlock(&o->lock);
        return;
    case 10: // GetAudioOutPlayedSampleCount
        pthread_mutex_lock(&o->lock);
        out_u64(r, o->played);
        pthread_mutex_unlock(&o->lock);
        return;
    case 11: { // FlushAudioOutBuffers -> whether any was pending: all are released at once
        pthread_mutex_lock(&o->lock);
        int any = release_all(o);
        pthread_mutex_unlock(&o->lock);
        if (any) signal_released(o);
        out_u32(r, (uint32_t)any);
        return;
    }
    case 12: // SetAudioOutVolume(volume)
        memcpy(&o->volume, r->in, 4);
        return;
    case 13: { // GetAudioOutVolume
        uint32_t v;
        memcpy(&v, &o->volume, 4);
        out_u32(r, v);
        return;
    }
    }
    unknown_cmd(self, r);
}

static void write_name(Buf b) {
    if (b.size < 10) return;
    uint64_t n = b.size < NAME ? b.size : NAME;
    memset((void *)b.addr, 0, n);
    memcpy((void *)b.addr, "DeviceOut", 9);
}

static void manager_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0:   // ListAudioOuts -> B names, count
    case 2: { // ListAudioOutsAuto
        Buf b = buf_out(r, 0);
        write_name(b);
        out_u32(r, b.size >= 10 ? 1 : 0);
        return;
    }
    case 1:   // OpenAudioOut(sample rate, channel count u16, -, aruid) A name, B name out; process
    case 3: { // OpenAudioOutAuto
        uint32_t rate = in_u32(r, 0), channels = in_u32(r, 4) & 0xffff;
        Buf name = buf_in(r, 0);
        char want[NAME + 1] = {0};
        if (name.size) memcpy(want, (const void *)name.addr, name.size < NAME ? name.size : NAME);
        if (want[0] && strcmp(want, "DeviceOut") != 0) rt_fatal("switch1: audout: device \"%s\" does not exist", want);
        if (rate && rate != RATE) {
            r->rc = AUDOUT_INVALID_SAMPLE_RATE;
            return;
        }
        if (channels != 0 && channels != 1 && channels != 2 && channels != 6) {
            r->rc = AUDOUT_INVALID_CHANNELS;
            return;
        }
        Out *o = calloc(1, sizeof *o);
        if (!o) rt_fatal("switch1: out of memory");
        pthread_mutex_init(&o->lock, NULL);
        o->channels = channels > 2 ? 6 : 2;
        o->volume = 1.0f;
        o->sink = sink_open(RATE, o->channels);
        o->event = event_new("audout buffer released");
        pthread_t t;
        if (pthread_create(&t, NULL, play_thread, o) != 0) rt_fatal("switch1: audout: cannot start the playback thread");
        pthread_detach(t);
        write_name(buf_out(r, 0));
        out_u32(r, RATE);
        out_u32(r, o->channels);
        out_u32(r, PCM16);
        out_u32(r, 1); // stopped
        out_object(r, sobj_new("audout:IAudioOut", out_handle, o));
        return;
    }
    }
    unknown_cmd(self, r);
}

SObj *srv_audout_open(void) { return sobj_new("audout:u", manager_handle, NULL); }
