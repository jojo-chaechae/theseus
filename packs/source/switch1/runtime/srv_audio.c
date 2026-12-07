// "audren:u": the audio renderer. A title describes voices (wave buffers of samples to play),
// mixes, effects and sinks in update requests; the renderer mixes a frame every
// sample_count / sample_rate seconds (5 ms) and signals the title's event. Frames are not mixed
// yet (no audio output): voices consume their wave buffers at their playback rate, so a title
// sees its buffers played and released in real time.
//
// An update request is a header with each section's size, then the sections in order: behavior,
// memory pools, voice channel resources, voices, effects, splitters, mixes, sinks, performance.
// The response holds a status per memory pool, voice, effect and sink, then performance,
// behavior (errors) and render info.
#define _GNU_SOURCE // clock_nanosleep
#include "horizon.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    AUDIO_INVALID_UPDATE_INFO = 0x5299, // audio (153): invalid update info (41)
    WAVE_BUFFERS = 4,
    HEADER = 0x40,
};

// The renderer revision a title asks for: "REV" and a number in the top byte.
static uint32_t revision_num(uint32_t rev) { return (rev - 0x30564552u) >> 24; } // 'R' 'E' 'V' '0'

typedef struct {
    int32_t start, end; // in samples
    uint8_t loop, stream_ended, sent;
    int32_t loop_count;
} WaveBuffer;

typedef struct {
    int in_use, is_new, listed;
    int state; // VS_*
    uint32_t sample_rate, channels;
    float pitch;
    WaveBuffer wb[WAVE_BUFFERS];
    uint8_t valid[WAVE_BUFFERS];
    uint32_t index;       // the wave buffer playing
    int64_t offset;       // samples played of it
    double carry;         // fraction of a sample
    uint64_t played;
    uint32_t consumed;
    uint32_t flush;
} Voice;

enum { VS_STARTED, VS_STOPPED, VS_REQUEST_STOP, VS_PAUSED };

typedef struct {
    pthread_mutex_t lock;
    uint32_t sample_rate, sample_count, mixes, voices, sinks, effects, splitter_infos, revision;
    uint32_t pools;
    Voice *voice;
    uint8_t *effect_enabled;
    int started;
    uint64_t frames;
    KObj *event;
    uint32_t time_limit;
} Renderer;

// ---- rendering --------------------------------------------------------------------------------

// One frame of a voice: what it plays, buffer by buffer. With r->lock held.
static void voice_frame(Renderer *r, Voice *v) {
    if (v->flush) { // FlushWaveBuffers: drop the next buffers unplayed
        uint32_t w = v->index;
        for (uint32_t i = 0; i < v->flush; i++, w = (w + 1) % WAVE_BUFFERS) {
            v->wb[w].sent = 1;
            if (v->valid[w]) {
                v->valid[w] = 0;
                v->consumed++;
                if (v->index == w) v->index = (v->index + 1) % WAVE_BUFFERS, v->offset = 0;
            }
        }
        v->flush = 0;
    }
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
        v->played = 0;
        v->carry = 0;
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
    double want = (double)r->sample_count * v->sample_rate / r->sample_rate * v->pitch + v->carry;
    int64_t need = (int64_t)want;
    v->carry = want - (double)need;
    for (int guard = 0; need > 0 && v->valid[v->index] && guard < 64; guard++) {
        WaveBuffer *b = &v->wb[v->index];
        int64_t len = b->end - b->start, take = len - v->offset < need ? len - v->offset : need;
        if (take < 0) take = 0;
        v->offset += take;
        v->played += (uint64_t)take;
        need -= take;
        if (v->offset < len) break;
        v->offset = 0;
        if (b->loop && b->loop_count != 0) {
            if (b->loop_count > 0) b->loop_count--;
            continue;
        }
        v->valid[v->index] = 0;
        v->index = (v->index + 1) % WAVE_BUFFERS;
        v->consumed++;
        if (b->stream_ended) v->played = 0;
    }
}

static void *render_thread(void *arg) {
    Renderer *r = arg;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    uint64_t period = (uint64_t)r->sample_count * 1000000000ull / r->sample_rate;
    for (;;) {
        next.tv_nsec += (long)period;
        while (next.tv_nsec >= 1000000000) next.tv_nsec -= 1000000000, next.tv_sec++;
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        pthread_mutex_lock(&r->lock);
        if (r->started) {
            for (uint32_t i = 0; i < r->voices; i++)
                if (r->voice[i].in_use) {
                    voice_frame(r, &r->voice[i]);
                    r->voice[i].is_new = 0;
                }
            r->frames++;
        }
        int started = r->started;
        pthread_mutex_unlock(&r->lock);
        if (started) {
            pthread_mutex_lock(&klock);
            event_signal(r->event);
            pthread_mutex_unlock(&klock);
        }
    }
    return NULL;
}

// ---- updates ---------------------------------------------------------------------------------

static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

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
    at += h[2] + h[4]; // voice channel resources: mix volumes only
    o += pool_out;

    // Voices.
    int v2 = voice_stride == 0x188;
    uint32_t wb_off = v2 ? 0x78 : 0x60, flush_off = v2 ? 0x171 : 0x159;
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
        }
        v->in_use = 1;
        v->sample_rate = rd32(p + 0xc);
        v->channels = rd32(p + 0x18);
        memcpy(&v->pitch, p + 0x1c, 4);
        if (play == 0) v->state = VS_STARTED;
        else if (play == 1 && v->state != VS_STOPPED) v->state = VS_REQUEST_STOP;
        else if (play == 2) v->state = VS_PAUSED;
        if (p[flush_off]) v->flush = p[flush_off];
        for (int w = 0; w < WAVE_BUFFERS; w++) {
            const uint8_t *b = p + wb_off + w * 0x38;
            if (b[0x1a]) continue; // already sent
            WaveBuffer nb;
            memcpy(&nb.start, b + 0x10, 4);
            memcpy(&nb.end, b + 0x14, 4);
            nb.loop = b[0x18];
            nb.stream_ended = b[0x19];
            memcpy(&nb.loop_count, b + 0x1c, 4);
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

    // Effects {type, new, enabled, ...}: used while enabled.
    uint32_t effect_in = r->effects ? h[5] / r->effects : 0;
    for (uint32_t i = 0; i < r->effects; i++) {
        const uint8_t *p = at + (uint64_t)i * effect_in;
        uint8_t *s = o + i * (rev >= 9 ? 0x90 : 0x10);
        if (p[1]) r->effect_enabled[i] = 2; // new
        if (!p[1]) r->effect_enabled[i] = p[2] ? 1 : 0;
        int used = r->started ? r->effect_enabled[i] != 0 : r->effect_enabled[i] == 2;
        s[0] = used ? 3 : 4; // used, removed
    }
    o += effect_out;
    o += sink_out; // sinks: device sinks report nothing
    wr32(o, 0);    // performance: no history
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
        out_u32(rq, r->mixes);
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
    case 6: { // ListAudioDeviceNameAuto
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
        ren->mixes = w[2];
        ren->voices = w[4];
        ren->sinks = w[5];
        ren->effects = w[6];
        ren->splitter_infos = w[9];
        ren->revision = w[12];
        ren->pools = ren->effects + ren->voices * WAVE_BUFFERS;
        ren->time_limit = 100;
        if (!ren->sample_rate || !ren->sample_count) rt_fatal("switch1: audren: sample rate %u, count %u", w[0], w[1]);
        if (p[0x23]) rt_fatal("switch1: audren: manual execution mode is not implemented");
        ren->voice = calloc(ren->voices ? ren->voices : 1, sizeof(Voice));
        ren->effect_enabled = calloc(ren->effects ? ren->effects : 1, 1);
        if (!ren->voice || !ren->effect_enabled) rt_fatal("switch1: out of memory");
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
