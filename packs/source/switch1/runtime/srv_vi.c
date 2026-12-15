// "vi:u", "vi:s", "vi:m": the display. A title draws into buffers it hands to a layer's buffer
// queue, an Android BufferQueue spoken to through binder parcels (IHOSBinderDriver). A display
// thread ticks at 60 Hz (or, when a game pack asks for it, at the host display's refresh rate;
// see vi_follow_host_refresh): it signals the vsync events and takes the oldest queued buffer of each
// layer as the one on screen, releasing the one before, and hands it to the display (rt/). Only
// one layer's frames can be shown. A queued buffer is shown once the render thread has run the
// submissions queued before it (its rendering is then recorded for the host GPU, ahead of the
// display's copy); the fence a title queues it with is not waited on. A
// shown buffer is released as soon as the display has copied it, not at the next frame.
// When pacing.enabled exists beside the image, the display thread reports one aggregate per 120
// display ticks: display tick spacing and late/missed deadlines, actual QueueBuffer intervals,
// queue depth and queue-to-dequeue delay. Without the marker, timing is untouched.
#include "horizon.h"
#include "vi_pacing.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    VI_OPERATION_FAILED = 0x272, // vi (114): operation failed (1)
    VI_NOT_FOUND = 0xe72,         // not found (7)
    SLOTS = 64,
    GRAPHIC_BUFFER = 0x16c, // NvGraphicBuffer
    FENCE = 0x24,           // num fences, 4 x {id, value}
    MAX_LAYERS = 8,
    VI_PACING_FRAMES = 120,
};

// Binder status codes.
enum { ST_OK = 0, ST_NEEDS_REALLOCATION = 1, ST_NO_INIT = -19, ST_BAD_VALUE = -22 };

enum { SLOT_FREE, SLOT_DEQUEUED, SLOT_QUEUED, SLOT_SHOWN };

typedef struct {
    uint64_t frames, shown, queued;
    uint64_t tick_gap[3]; // actual display tick spacing rounded to nominal ticks: 1, 2, 3+
    uint64_t tick_gaps;
    uint64_t late_ticks, late_ns_sum, late_ns_max, missed_ticks;
    uint64_t producer_gap[3]; // QueueBuffer intervals in nominal ticks: 1, 2, 3+
    uint64_t producer_gaps;
    uint64_t producer_ns_sum, producer_ns_max;
    uint64_t depth_n, depth_sum, depth_max; // queued buffers when a frame is taken, including it
    uint64_t show_n, show_ns_sum, show_ns_max; // QueueBuffer to display-tick delay
    ViPacingEvents events; // WaitForAddress and NVN present-interval observations
} ViPacingWindow;

typedef struct {
    uint64_t tick_ns;      // nominal display tick in ns
    uint64_t last_tick_ns; // previous display tick (0 before the first)
    ViPacingWindow win;
} ViPacing;

typedef struct {
    int used, connected;
    struct {
        int state, has_buffer;
        uint8_t buffer[GRAPHIC_BUFFER];
        uint64_t frame;
        uint64_t queued_ns; // monotonic QueueBuffer time when pacing is enabled
        int32_t crop[4]; // left, top, right, bottom as queued; all zero for the whole buffer
        uint32_t transform; // the buffer transform as queued (2: shown upside down)
        uint64_t gpu_queued; // GPU submissions queued before it (gpu_queued)
    } slots[SLOTS];
    int queue[SLOTS], nqueue; // queued slots, oldest first
    uint64_t frames;
    uint64_t last_queue_ns; // previous QueueBuffer time on this layer
    KObj *buffer_event; // a buffer was released
} Layer;

static struct {
    pthread_mutex_t lock;
    pthread_cond_t released;
    Layer layers[MAX_LAYERS]; // layer id and binder id = index + 1
    KObj *vsync;
    int started;
    int pacing_on;
    ViPacing pacing;
} vi = {.lock = PTHREAD_MUTEX_INITIALIZER, .released = PTHREAD_COND_INITIALIZER};

// Tick at the host display's refresh rate instead of 60 Hz.
static int follow_host;

void vi_follow_host_refresh(void) { __atomic_store_n(&follow_host, 1, __ATOMIC_RELAXED); }

// The display thread's tick in ns.
static long tick_ns(void) {
    uint32_t mhz = __atomic_load_n(&follow_host, __ATOMIC_RELAXED) ? switch1_display_refresh_mhz() : 0;
    return mhz ? (long)(1000000000000ull / mhz) : 16666667;
}

// Frames queued on any layer since boot (vi_frames: hid replays recorded input by it).
static uint64_t queued_frames;

uint64_t vi_frames(void) { return __atomic_load_n(&queued_frames, __ATOMIC_RELAXED); }

// ---- pacing diagnostics ----------------------------------------------------------------------

static void vi_pacing_ms(char *out, size_t size, uint64_t ns) {
    uint64_t hundredths = (ns + 5000) / 10000;
    snprintf(out, size, "%llu.%02llu", (unsigned long long)(hundredths / 100), (unsigned long long)(hundredths % 100));
}

static void vi_pacing_last(char *out, size_t size, int32_t value) {
    if (value < 0) snprintf(out, size, "-");
    else snprintf(out, size, "%d", (int)value);
}

static uint64_t vi_pacing_avg(uint64_t sum, uint64_t n) { return n ? (sum + n / 2) / n : 0; }

static void vi_pacing_queued(ViPacing *p, uint64_t gap_ns, int have_gap) {
    p->win.queued++;
    if (!have_gap) return;
    p->win.producer_gap[vi_pacing_tick_bin(gap_ns, p->tick_ns)]++;
    p->win.producer_gaps++;
    p->win.producer_ns_sum += gap_ns;
    if (gap_ns > p->win.producer_ns_max) p->win.producer_ns_max = gap_ns;
}

static void vi_pacing_tick(ViPacing *p, uint64_t now_ns, uint64_t deadline_ns) {
    ViPacingWindow *w = &p->win;
    w->frames++;
    if (p->last_tick_ns && now_ns >= p->last_tick_ns) {
        w->tick_gap[vi_pacing_tick_bin(now_ns - p->last_tick_ns, p->tick_ns)]++;
        w->tick_gaps++;
    }
    p->last_tick_ns = now_ns;
    if (now_ns > deadline_ns) {
        uint64_t late = now_ns - deadline_ns;
        w->late_ticks++;
        w->late_ns_sum += late;
        if (late > w->late_ns_max) w->late_ns_max = late;
        // Catch-up iterations each account for their own deadline.
        if (p->tick_ns && late >= p->tick_ns) w->missed_ticks++;
    }
}

static void vi_pacing_shown(ViPacing *p, uint64_t now_ns, uint64_t queued_ns, uint32_t depth) {
    ViPacingWindow *w = &p->win;
    w->shown++;
    if (queued_ns && now_ns >= queued_ns) {
        uint64_t delay = now_ns - queued_ns;
        w->show_n++;
        w->show_ns_sum += delay;
        if (delay > w->show_ns_max) w->show_ns_max = delay;
    }
    w->depth_n++;
    w->depth_sum += depth;
    if (depth > w->depth_max) w->depth_max = depth;
}

static int vi_pacing_due(const ViPacing *p) { return p->win.frames >= VI_PACING_FRAMES; }

static void vi_pacing_flush(ViPacing *p, ViPacingWindow *out) {
    *out = p->win;
    vi_pacing_take(&out->events);
    memset(&p->win, 0, sizeof p->win);
}

static void vi_pacing_format(const ViPacingWindow *w, char *out, size_t size) {
    char producer_avg[24], producer_max[24], late_max[24], show_avg[24], show_max[24], wait_avg[24], wait_max[24];
    char last_get[16], last_set[16];
    vi_pacing_ms(producer_avg, sizeof producer_avg, vi_pacing_avg(w->producer_ns_sum, w->producer_gaps));
    vi_pacing_ms(producer_max, sizeof producer_max, w->producer_ns_max);
    vi_pacing_ms(late_max, sizeof late_max, w->late_ns_max);
    vi_pacing_ms(show_avg, sizeof show_avg, vi_pacing_avg(w->show_ns_sum, w->show_n));
    vi_pacing_ms(show_max, sizeof show_max, w->show_ns_max);
    vi_pacing_ms(wait_avg, sizeof wait_avg, vi_pacing_avg(w->events.wait_ns_sum, w->events.wait_count));
    vi_pacing_ms(wait_max, sizeof wait_max, w->events.wait_ns_max);
    vi_pacing_last(last_get, sizeof last_get, w->events.last_interval);
    vi_pacing_last(last_set, sizeof last_set, w->events.last_set);
    uint64_t depth10 = w->depth_n ? (w->depth_sum * 10 + w->depth_n / 2) / w->depth_n : 0;
    snprintf(out, size,
             "[vi pacing] %llu ticks: taken %llu, queued %llu | "
             "tick 1/2/3+ %llu/%llu/%llu, late %llu (max %sms), missed %llu | "
             "producer 1/2/3+ %llu/%llu/%llu, avg %sms max %sms | "
             "depth avg %llu.%llu max %llu | queue->dequeue avg %sms max %sms | "
             "present get 0/1/2/3+ %llu/%llu/%llu/%llu (last %s), set %llu/%llu/%llu/%llu (last %s), changes %llu | "
             "WaitForAddress n=%llu avg %sms max %sms, 1/2/3+ %llu/%llu/%llu, near tick %llu",
             (unsigned long long)w->frames, (unsigned long long)w->shown, (unsigned long long)w->queued,
             (unsigned long long)w->tick_gap[0], (unsigned long long)w->tick_gap[1],
             (unsigned long long)w->tick_gap[2], (unsigned long long)w->late_ticks, late_max,
             (unsigned long long)w->missed_ticks, (unsigned long long)w->producer_gap[0],
             (unsigned long long)w->producer_gap[1], (unsigned long long)w->producer_gap[2], producer_avg,
             producer_max, (unsigned long long)(depth10 / 10), (unsigned long long)(depth10 % 10),
             (unsigned long long)w->depth_max, show_avg, show_max,
             (unsigned long long)w->events.get_interval[0], (unsigned long long)w->events.get_interval[1],
             (unsigned long long)w->events.get_interval[2], (unsigned long long)w->events.get_interval[3], last_get,
             (unsigned long long)w->events.set_interval[0], (unsigned long long)w->events.set_interval[1],
             (unsigned long long)w->events.set_interval[2], (unsigned long long)w->events.set_interval[3], last_set,
             (unsigned long long)w->events.interval_changes, (unsigned long long)w->events.wait_count, wait_avg,
             wait_max, (unsigned long long)w->events.wait_ticks[0], (unsigned long long)w->events.wait_ticks[1],
             (unsigned long long)w->events.wait_ticks[2], (unsigned long long)w->events.wait_near_tick);
}

static int vi_pacing_enabled(void) {
    char path[4096];
    beside_image(path, sizeof path, "pacing.enabled");
    return pal_stat(path, 1, NULL) == PAL_FILE;
}

// ---- the display thread ----------------------------------------------------------------------

// With vi.lock held.
static void release_slot(Layer *l, int s) {
    l->slots[s].state = SLOT_FREE;
    l->slots[s].queued_ns = 0;
    pthread_mutex_lock(&klock);
    event_signal(l->buffer_event);
    pthread_mutex_unlock(&klock);
    pthread_cond_broadcast(&vi.released);
}

// NvGraphicBuffer, as u32 words: the surface's fields.
enum {
    GB_WIDTH = 23,
    GB_HEIGHT = 24,
    GB_FORMAT = 25, // u64
    GB_LAYOUT = 27,
    GB_PITCH = 28,
    GB_NVMAP = 29,
    GB_OFFSET = 30,
    GB_BLOCK_HEIGHT_LOG2 = 32,
    GB_SIZE = 37,
};

// Shows the `crop` of a graphic buffer's surface; the slot stays SHOWN, so the title leaves it
// alone meanwhile.
static void show(const uint8_t *gb, const int32_t crop[4], uint32_t transform) {
    uint32_t w[GRAPHIC_BUFFER / 4];
    memcpy(w, gb, sizeof w);
    uint64_t format, size;
    memcpy(&format, &w[GB_FORMAT], 8);
    uint64_t base = nvmap_address(w[GB_NVMAP], &size);
    if (!base || (uint64_t)w[GB_OFFSET] + w[GB_SIZE] > size)
        rt_fatal("switch1: vi: a queued buffer's surface (nvmap %#x, offset %#x, %#x bytes) is not in its memory",
                 w[GB_NVMAP], w[GB_OFFSET], w[GB_SIZE]);
    switch1_display_frame((const void *)(uintptr_t)(base + w[GB_OFFSET]), w[GB_SIZE], w[GB_WIDTH], w[GB_HEIGHT],
                          w[GB_PITCH], w[GB_LAYOUT], w[GB_BLOCK_HEIGHT_LOG2], format, crop, transform);
}

static void *display_thread(void *arg) {
    (void)arg;
    uint64_t next = pal_now_ns();
    int pacing_on = vi.pacing_on;
    if (pacing_on) {
        pthread_mutex_lock(&vi.lock);
        vi.pacing.tick_ns = tick_ns();
        vi.pacing.last_tick_ns = next;
        pthread_mutex_unlock(&vi.lock);
    }
    int shown_layer = -1;
    for (;;) {
        uint8_t frame[GRAPHIC_BUFFER];
        int32_t crop[4];
        uint32_t transform = 0;
        uint64_t gpu_seq = 0, queued_ns = 0;
        uint32_t queue_depth = 0;
        int have_frame = 0, shown_slot = -1;
        Layer *shown_on = NULL;
        uint64_t tick_len = tick_ns();
        next += tick_len;
        pal_sleep_until_ns(next);
        pthread_mutex_lock(&vi.lock);
        uint64_t tick_now = pacing_on ? pal_now_ns() : 0;
        if (pacing_on) {
            vi.pacing.tick_ns = tick_len;
            vi_pacing_publish_tick(tick_now, tick_len);
        }
        for (int i = 0; i < MAX_LAYERS; i++) {
            Layer *l = &vi.layers[i];
            if (!l->used || !l->nqueue) continue;
            for (int s = 0; s < SLOTS; s++)
                if (l->slots[s].state == SLOT_SHOWN) release_slot(l, s);
            l->slots[l->queue[0]].state = SLOT_SHOWN;
            if (shown_layer < 0) shown_layer = i;
            if (shown_layer != i) rt_fatal("switch1: vi: a second layer shows frames; composing layers is not implemented");
            queued_ns = l->slots[l->queue[0]].queued_ns;
            queue_depth = (uint32_t)l->nqueue; // includes the frame being taken
            memcpy(frame, l->slots[l->queue[0]].buffer, GRAPHIC_BUFFER);
            memcpy(crop, l->slots[l->queue[0]].crop, sizeof crop);
            transform = l->slots[l->queue[0]].transform;
            gpu_seq = l->slots[l->queue[0]].gpu_queued;
            have_frame = 1;
            shown_slot = l->queue[0], shown_on = l;
            memmove(l->queue, l->queue + 1, (size_t)--l->nqueue * sizeof l->queue[0]);
        }
        int pacing_flush = 0;
        ViPacingWindow pacing_report = {0};
        if (pacing_on) {
            vi_pacing_tick(&vi.pacing, tick_now, next);
            if (have_frame) vi_pacing_shown(&vi.pacing, tick_now, queued_ns, queue_depth);
            if (vi_pacing_due(&vi.pacing)) {
                vi_pacing_flush(&vi.pacing, &pacing_report);
                pacing_flush = 1;
            }
        }
        pthread_mutex_unlock(&vi.lock);
        if (have_frame) {
            gpu_wait_run(gpu_seq);
            show(frame, crop, transform);
            // The frame was copied out of the buffer: the producer may render into it again.
            pthread_mutex_lock(&vi.lock);
            if (shown_on->used && shown_on->slots[shown_slot].state == SLOT_SHOWN) release_slot(shown_on, shown_slot);
            pthread_mutex_unlock(&vi.lock);
        } else switch1_display_poll();
        pthread_mutex_lock(&klock);
        if (vi.vsync) event_signal(vi.vsync);
        pthread_mutex_unlock(&klock);
        if (pacing_flush) {
            char line[1024];
            vi_pacing_format(&pacing_report, line, sizeof line);
            rt_log("%s\n", line);
        }
    }
    return NULL;
}

static void vi_start(void) {
    pthread_mutex_lock(&vi.lock);
    if (!vi.started) {
        vi.started = 1;
        vi.pacing_on = vi_pacing_enabled();
        vi.pacing.tick_ns = tick_ns();
        vi_pacing_enable(vi.pacing_on);
        vi_pacing_set_period(vi.pacing.tick_ns);
        pthread_cond_init(&vi.released, NULL);
        pthread_t t;
        if (pthread_create(&t, NULL, display_thread, NULL) != 0) rt_fatal("switch1: vi: cannot start the display thread");
        pthread_detach(t);
    }
    pthread_mutex_unlock(&vi.lock);
}

uint64_t vi_layer_new(void) {
    vi_start();
    pthread_mutex_lock(&vi.lock);
    for (int i = 0; i < MAX_LAYERS; i++)
        if (!vi.layers[i].used) {
            Layer *l = &vi.layers[i];
            KObj *e = l->buffer_event;
            memset(l, 0, sizeof *l);
            l->used = 1;
            l->buffer_event = e ? e : event_new("vi buffer released");
            pthread_mutex_unlock(&vi.lock);
            return (uint64_t)i + 1;
        }
    rt_fatal("switch1: vi: too many layers");
}

static Layer *layer_get(uint64_t id) {
    return id >= 1 && id <= MAX_LAYERS && vi.layers[id - 1].used ? &vi.layers[id - 1] : NULL;
}

// ---- parcels ---------------------------------------------------------------------------------
// A parcel: header {data size, data offset, objects size, objects offset}, then 4-byte aligned
// fields. A request's data starts with the interface token: u32, length, length + 1 UTF-16 units.

typedef struct {
    const uint8_t *p;
    uint64_t n, at;
} In;

static void in_need(In *in, uint64_t size) {
    if (in->at + size > in->n) rt_fatal("switch1: vi: a parcel is shorter than its transaction");
}
static uint32_t rd32(In *in) {
    in_need(in, 4);
    uint32_t v;
    memcpy(&v, in->p + in->at, 4);
    in->at += 4;
    return v;
}
static uint64_t rd64(In *in) {
    uint64_t lo = rd32(in);
    return lo | (uint64_t)rd32(in) << 32;
}
static const uint8_t *rd_bytes(In *in, uint64_t size) {
    in_need(in, size);
    const uint8_t *p = in->p + in->at;
    in->at += (size + 3) & ~3ull;
    return p;
}
// A flattened object: s64 size, then the object, which must be `size` bytes.
static const uint8_t *rd_flat(In *in, uint64_t size) {
    uint64_t n = rd64(in);
    if (n != size) rt_fatal("switch1: vi: flattened object of %llu bytes, expected %llu", (unsigned long long)n, (unsigned long long)size);
    return rd_bytes(in, size);
}

typedef struct {
    uint8_t data[0x400];
    uint32_t n;
} Out;

static void wr(Out *o, const void *p, uint32_t size) {
    if (o->n + ((size + 3) & ~3u) > sizeof o->data) rt_fatal("switch1: vi: reply parcel too large");
    memcpy(o->data + o->n, p, size);
    o->n += (size + 3) & ~3u;
}
static void wr32(Out *o, uint32_t v) { wr(o, &v, 4); }

// Serializes a parcel of `data` and `objects` zero bytes into b; returns its size.
static uint64_t parcel_write(Buf b, const Out *data, uint32_t objects) {
    uint32_t h[4] = {data->n, 16, objects, 16 + data->n};
    uint64_t size = 16 + data->n + objects;
    uint8_t tmp[16 + sizeof data->data + 16] = {0};
    memcpy(tmp, h, 16);
    memcpy(tmp + 16, data->data, data->n);
    memcpy((void *)b.addr, tmp, size < b.size ? size : b.size);
    return size;
}

// ---- the buffer queue (IGraphicBufferProducer) ------------------------------------------------

static void no_fence(Out *o) {
    uint32_t f[9] = {0, (uint32_t)-1, 0, (uint32_t)-1, 0, (uint32_t)-1, 0, (uint32_t)-1, 0};
    wr32(o, 1);  // present
    uint64_t size = FENCE;
    wr(o, &size, 8);
    wr(o, f, FENCE);
}

static void queue_output(Out *o, Layer *l) {
    uint32_t q[4] = {DISPLAY_WIDTH, DISPLAY_HEIGHT, 0, (uint32_t)l->nqueue};
    wr(o, q, 16);
}

static int32_t transact(Layer *l, uint32_t code, In *in, Out *o) {
    switch (code) {
    case 1: { // RequestBuffer(slot) -> buffer
        uint32_t s = rd32(in);
        if (s >= SLOTS || !l->slots[s].has_buffer) {
            wr32(o, 0);
            return ST_BAD_VALUE;
        }
        wr32(o, 1);
        uint64_t size = GRAPHIC_BUFFER;
        wr(o, &size, 8);
        wr(o, l->slots[s].buffer, GRAPHIC_BUFFER);
        return ST_OK;
    }
    case 2: // SetBufferCount
        return ST_OK;
    case 3: { // DequeueBuffer(async, width, height, format, usage) -> slot, fence
        // "async" adds a buffer to the queue on Android; it does not make the call non-blocking
        // (only a queue whose producer and consumer are both the app's does that). Waits for a
        // buffer the display released.
        rd32(in);
        int best = -1;
        for (;;) {
            for (int s = 0; s < SLOTS; s++)
                if (l->slots[s].has_buffer && l->slots[s].state == SLOT_FREE &&
                    (best < 0 || l->slots[s].frame < l->slots[best].frame))
                    best = s;
            if (best >= 0) break;
            int any = 0;
            for (int s = 0; s < SLOTS; s++) any |= l->slots[s].has_buffer;
            if (!any) rt_fatal("switch1: vi: a buffer was dequeued before any was preallocated");
            pthread_cond_wait(&vi.released, &vi.lock);
        }
        l->slots[best].state = SLOT_DEQUEUED;
        wr32(o, (uint32_t)best);
        no_fence(o);
        return ST_OK;
    }
    case 7: { // QueueBuffer(slot, flattened input: timestamp, auto timestamp, crop at 12, transform at 32, ... fence)
        uint32_t s = rd32(in);
        const uint8_t *input = rd_flat(in, 84);
        if (s >= SLOTS || l->slots[s].state != SLOT_DEQUEUED) return ST_BAD_VALUE;
        memcpy(l->slots[s].crop, input + 12, sizeof l->slots[s].crop);
        memcpy(&l->slots[s].transform, input + 32, sizeof l->slots[s].transform);
        l->slots[s].state = SLOT_QUEUED;
        l->slots[s].frame = ++l->frames;
        l->slots[s].gpu_queued = gpu_queued();
        __atomic_add_fetch(&queued_frames, 1, __ATOMIC_RELAXED);
        l->queue[l->nqueue++] = (int)s;
        if (vi.pacing_on) {
            uint64_t now = pal_now_ns();
            l->slots[s].queued_ns = now;
            int have_gap = l->last_queue_ns != 0 && now >= l->last_queue_ns;
            uint64_t gap = have_gap ? now - l->last_queue_ns : 0;
            l->last_queue_ns = now;
            vi_pacing_queued(&vi.pacing, gap, have_gap);
        }
        queue_output(o, l);
        return ST_OK;
    }
    case 8: { // CancelBuffer(slot, flattened fence)
        uint32_t s = rd32(in);
        rd_flat(in, FENCE);
        if (s < SLOTS && l->slots[s].state == SLOT_DEQUEUED) release_slot(l, (int)s);
        return ST_OK;
    }
    case 9: { // Query(what) -> value
        uint32_t what = rd32(in), v;
        switch (what) {
        case 0: v = DISPLAY_WIDTH; break;  // width
        case 1: v = DISPLAY_HEIGHT; break;  // height
        case 2: v = 1; break;          // format: RGBA8888
        case 3: v = 1; break;          // min undequeued buffers
        case 10: v = 0; break;         // consumer usage bits
        default: rt_fatal("switch1: vi: buffer queue query %u is not implemented", what);
        }
        wr32(o, v);
        return ST_OK;
    }
    case 10: { // Connect(has listener, api, controlled by app) -> output
        if (rd32(in)) rt_fatal("switch1: vi: producer listeners are not implemented");
        l->connected = 1;
        queue_output(o, l);
        return ST_OK;
    }
    case 11: // Disconnect(api): every buffer back
        l->connected = 0;
        for (int s = 0; s < SLOTS; s++)
            if (l->slots[s].state != SLOT_FREE) release_slot(l, s);
        l->nqueue = 0;
        l->last_queue_ns = 0;
        return ST_OK;
    case 14: { // SetPreallocatedBuffer(slot, buffer object or none)
        uint32_t s = rd32(in);
        if (s >= SLOTS) return ST_BAD_VALUE;
        if (rd32(in)) {
            memcpy(l->slots[s].buffer, rd_flat(in, GRAPHIC_BUFFER), GRAPHIC_BUFFER);
            l->slots[s].has_buffer = 1;
        } else {
            l->slots[s].has_buffer = 0;
        }
        release_slot(l, (int)s); // a free buffer: the producer may dequeue
        l->slots[s].frame = 0;
        return ST_OK;
    }
    }
    rt_fatal("switch1: vi: buffer queue transaction %u is not implemented", code);
}

static void binder_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0:   // TransactParcel(binder, code, flags) A -> B
    case 3: { // TransactParcelAuto
        uint32_t id = in_u32(r, 0), code = in_u32(r, 4);
        Buf bi = buf_in(r, 0), bo = buf_out(r, 0);
        pthread_mutex_lock(&vi.lock);
        Layer *l = layer_get(id);
        if (!l) rt_fatal("switch1: vi: binder %u does not exist", id);
        In in = {(const uint8_t *)bi.addr, bi.size, 4};
        in.at = rd32(&in); // the header's data offset
        rd32(&in); // interface token: strict mode policy, length, name
        uint32_t len = rd32(&in);
        rd_bytes(&in, ((uint64_t)len + 1) * 2);
        Out o = {.n = 0};
        int32_t st = transact(l, code, &in, &o);
        static int trace = -1;
        if (trace < 0) trace = getenv("THESEUS_TRACE_VI") != NULL;
        if (trace) rt_log("[vi] binder %u transaction %u -> %d (%u bytes)\n", id, code, st, o.n);
        wr32(&o, (uint32_t)st);
        parcel_write(bo, &o, 0);
        pthread_mutex_unlock(&vi.lock);
        return;
    }
    case 1: // AdjustRefcount(binder, add, type): layers live until closed
        return;
    case 2: { // GetNativeHandle(binder, type) -> the buffer released event
        pthread_mutex_lock(&vi.lock);
        Layer *l = layer_get(in_u32(r, 0));
        KObj *e = l ? l->buffer_event : NULL;
        pthread_mutex_unlock(&vi.lock);
        if (!e) rt_fatal("switch1: vi: binder %u does not exist", in_u32(r, 0));
        out_copy_handle(r, handle_open(e));
        return;
    }
    }
    unknown_cmd(self, r);
}

// ---- display services ------------------------------------------------------------------------

static int display_name_ok(const uint8_t *name) {
    static const char *const names[] = {"Default", "External", "Edid", "Internal", "Null"};
    char n[0x40];
    memcpy(n, name, 0x40);
    n[0x3f] = 0;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(n, names[i])) return 1;
    return 0;
}

// The parcel a title builds its native window from: {magic 2, pid 1, binder id, pad, "dispdrv"}.
static uint64_t native_window(Buf b, uint64_t binder) {
    Out o = {.n = 0};
    uint32_t w[10] = {2, 1, (uint32_t)binder, (uint32_t)(binder >> 32), 0, 0, 0, 0, 0, 0};
    memcpy(&w[6], "dispdrv", 8);
    wr(&o, w, sizeof w);
    return parcel_write(b, &o, 4); // one (zero) object entry follows the data
}

static void system_display_handle(SObj *self, Req *r) { unknown_cmd(self, r); }

static void manager_display_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 2010: // CreateManagedLayer(flags, display, aruid) -> layer
        out_u64(r, vi_layer_new());
        return;
    case 2011: // DestroyManagedLayer
        return;
    case 6000: // AddToLayerStack
    case 6002: // SetLayerVisibility
        return;
    }
    unknown_cmd(self, r);
}

static void display_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 100: // GetRelayService
    case 103: // GetIndirectDisplayTransactionService
        out_object(r, sobj_new("vi:IHOSBinderDriver", binder_handle, NULL));
        return;
    case 101: // GetSystemDisplayService
        out_object(r, sobj_new("vi:ISystemDisplayService", system_display_handle, NULL));
        return;
    case 102: // GetManagerDisplayService
        out_object(r, sobj_new("vi:IManagerDisplayService", manager_display_handle, NULL));
        return;
    case 1000: { // ListDisplays -> count, B buffer of DisplayInfo
        Buf b = buf_out(r, 0);
        if (b.size >= 0x60) {
            uint8_t info[0x60] = {0};
            memcpy(info, "Default", 8);
            info[0x40] = 1; // limited layers
            uint64_t v[3] = {1, 1920, 1080};
            memcpy(info + 0x48, v, sizeof v);
            memcpy((void *)b.addr, info, sizeof info);
        }
        out_u64(r, b.size >= 0x60);
        return;
    }
    case 1010: // OpenDisplay(name) -> display id
        if (!display_name_ok(r->in)) r->rc = VI_OPERATION_FAILED;
        else out_u64(r, 1);
        return;
    case 1011: // OpenDefaultDisplay
        out_u64(r, 1);
        return;
    case 1020: // CloseDisplay
    case 1101: // SetDisplayEnabled
        return;
    case 1102: // GetDisplayResolution(display) -> width, height
        out_u64(r, DISPLAY_WIDTH);
        out_u64(r, DISPLAY_HEIGHT);
        return;
    case 2020: { // OpenLayer(display name, layer, aruid) -> size, B native window
        uint64_t id = in_u64(r, 0x40);
        pthread_mutex_lock(&vi.lock);
        int ok = layer_get(id) != NULL;
        pthread_mutex_unlock(&vi.lock);
        if (!ok) {
            r->rc = VI_NOT_FOUND;
            return;
        }
        out_u64(r, native_window(buf_out(r, 0), id));
        return;
    }
    case 2021: // CloseLayer
        return;
    case 2030: { // CreateStrayLayer(flags, display) -> layer, size, B native window
        uint64_t id = vi_layer_new();
        out_u64(r, id);
        out_u64(r, native_window(buf_out(r, 0), id));
        return;
    }
    case 2031: { // DestroyStrayLayer
        pthread_mutex_lock(&vi.lock);
        Layer *l = layer_get(in_u64(r, 0));
        if (l) l->used = 0;
        pthread_mutex_unlock(&vi.lock);
        if (!l) r->rc = VI_NOT_FOUND;
        return;
    }
    case 2101: // SetLayerScalingMode(mode, layer)
        if (in_u32(r, 0) > 4) r->rc = VI_OPERATION_FAILED;
        return;
    case 2102: { // ConvertScalingMode(mode) -> converted
        static const uint64_t conv[5] = {3, 0, 1, 2, 4};
        uint32_t m = in_u32(r, 0);
        if (m > 4) r->rc = VI_OPERATION_FAILED;
        else out_u64(r, conv[m]);
        return;
    }
    case 2460: { // GetIndirectLayerImageRequiredMemoryInfo(width, height) -> size, alignment
        uint64_t size = in_u64(r, 0) * in_u64(r, 8) * 4;
        out_u64(r, (size + 0x1ffff) & ~0x1ffffull);
        out_u64(r, 0x1000);
        return;
    }
    case 5202: { // GetDisplayVsyncEvent(display)
        vi_start();
        pthread_mutex_lock(&klock);
        if (!vi.vsync) vi.vsync = event_new("vi vsync");
        KObj *e = vi.vsync;
        pthread_mutex_unlock(&klock);
        out_copy_handle(r, handle_open(e));
        return;
    }
    }
    unknown_cmd(self, r);
}

static void root_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // GetDisplayService(policy) on vi:u
    case 1: // on vi:s
    case 2: // on vi:m
        out_object(r, sobj_new("vi:IApplicationDisplayService", display_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_vi_open(void) { return sobj_new("vi", root_handle, NULL); }
