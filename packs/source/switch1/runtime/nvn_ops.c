// Observe the guest driver's calls. No lock spans a guest call (it may wait or call back).
// Reserve serials at entry and deliver the completed prefix of each queue in order.
#include "nvn_commands.h"
#include "theseus/pal.h"
#include "vi_pacing.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum Kind { DEVICE, QUEUE, SYNC, WINDOW };
typedef struct Pending {
    struct Pending *next;
    NvnOp op;
    int ready;
} Pending;

enum { BUCKETS = 256 };
typedef struct Stream {
    uint64_t serial, delivered, commands, draws, dispatches, gaps;
    int warned;
    Pending *head, *tail;
    int draining;
    uint64_t since, counts[ACTIONS], handles, last_waits, last_acquires;
    struct Stream *next_all; // debug: replay worker scan list
} Stream;

#define OBSERVATIONS(X) \
    X(DeviceFinalizeCommandHandle, device_finalize_command_handle, DEVICE) \
    X(DeviceGetInteger, device_get_integer, DEVICE) \
    X(DeviceGetSeparateSamplerHandle, device_get_separate_sampler_handle, DEVICE) \
    X(DeviceGetSeparateTextureHandle, device_get_separate_texture_handle, DEVICE) \
    X(DeviceGetTextureHandle, device_get_texture_handle, DEVICE) \
    X(DeviceGetTimestampInNanoseconds, device_get_timestamp_in_nanoseconds, DEVICE) \
    X(DeviceRegisterFastClearColor, device_register_fast_clear_color, DEVICE) \
    X(DeviceRegisterFastClearDepth, device_register_fast_clear_depth, DEVICE) \
    X(DeviceSetDepthMode, device_set_depth_mode, DEVICE) \
    X(DeviceSetWindowOriginMode, device_set_window_origin_mode, DEVICE) \
    X(QueueSetDebugLabel, queue_set_debug_label, QUEUE) \
    X(WindowSetDebugLabel, window_set_debug_label, WINDOW) \
    X(WindowGetPresentInterval, window_get_present_interval, WINDOW) \
    X(WindowSetPresentInterval, window_set_present_interval, WINDOW)
#define METHOD(method, fn, kind) M_##method,
enum { OBSERVATIONS(METHOD) METHODS };
typedef struct {
    uint64_t x1, x2, x0_out;
} Sample;

typedef struct Object {
    struct Object *next;
    uint64_t address, generation;
    enum Kind kind;
    unsigned char builder[64]; // value at Initialize, including any guest-side copies
    uint64_t device; // SyncInitialize
    Stream *stream;
    struct {
        uint64_t queue, serial, timeout;
        uint32_t result;
    } sync;
    struct {
        uint64_t sync;
        int32_t slot, crop[4], textures;
        uint64_t texture[4];
        uint32_t result;
    } window;
    Sample last[METHODS];
} Object;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Object *objects[BUCKETS];
static uint64_t generation;
static int trace, record, replacing;
static NvnConsume consume_op;
static void (*fence_waiter)(uint64_t, uint64_t);
static int (*fence_signaler)(uint64_t, uint64_t);
static uint64_t host_waits, acquires;
static uint64_t prof_drain_ns, prof_outside_ns; // debug: drain() total vs guest-thread time outside enqueue
static pthread_cond_t work_cond = PTHREAD_COND_INITIALIZER; // debug: replay worker wakeups
static Stream *all_streams;
static int replay_on;
static uint64_t replay_lag;
static void *replay_main(void *unused);

void nvn_ops_prof(uint64_t *drain_ns, uint64_t *outside_ns) { // debug: snapshot and reset
    *drain_ns = __atomic_exchange_n(&prof_drain_ns, 0, __ATOMIC_RELAXED);
    *outside_ns = __atomic_exchange_n(&prof_outside_ns, 0, __ATOMIC_RELAXED);
}

void nvn_ops_fence_waiter(void (*fn)(uint64_t, uint64_t)) { fence_waiter = fn; }
void nvn_ops_fence_signaler(int (*fn)(uint64_t, uint64_t)) { fence_signaler = fn; }

void nvn_ops_start(int trace_ops, int record_commands, int replace, NvnConsume consumer) {
    record = record_commands;
    replacing = replace;
    consume_op = consumer;
    trace = trace_ops;
    { const char *e = getenv("THESEUS_NVN_REPLAY"); // debug: replay-thread A/B (lag in ops)
      if (e && *e && *e != '0' && replacing) {
          replay_lag = strtoull(e, NULL, 0);
          if (!replay_lag) replay_lag = 2;
          pthread_t th;
          if (pthread_create(&th, NULL, replay_main, NULL) == 0) {
              pthread_detach(th), replay_on = 1;
              rt_log("switch1: NVN replay worker on (lag %" PRIu64 " ops)\n", replay_lag);
          } else rt_log("switch1: NVN replay worker failed to start, inline drain\n");
      } }
}

static void window_textures(Object *o, uint64_t builder);

static Object **lookup(uint64_t address, enum Kind kind) {
    Object **p = &objects[(address >> 6) % BUCKETS];
    while (*p && ((*p)->address != address || (*p)->kind != kind)) p = &(*p)->next;
    return p;
}

static void retire(Object **p) {
    Object *o = *p;
    if (!o) return;
    *p = o->next;
    if (o->stream) {
        if (o->stream->head || o->stream->draining)
            rt_fatal("switch1: NVN queue %#" PRIx64 " retired during publication", o->address);
        for (Stream **pp = &all_streams; *pp; pp = &(*pp)->next_all) // debug: replay worker list
            if (*pp == o->stream) { *pp = o->stream->next_all; break; }
        pthread_cond_broadcast(&work_cond);
        free(o->stream);
    }
    free(o);
}

static void lifetime(ThCtx *c, ThGuestFn original, enum Kind kind, int init) {
    uint64_t address = c->x[0], arg = c->x[1];
    original(c);
    if (init && !(uint8_t)c->x[0]) return;
    if (kind == DEVICE) nvn_forget_handles(address);
    pthread_mutex_lock(&lock);
    Object **p = lookup(address, kind);
    retire(p);
    if (init) {
        Object *o = calloc(1, sizeof *o);
        if (!o) rt_fatal("switch1: NVN object allocation at %#" PRIx64, address);
        o->kind = kind;
        o->address = address;
        o->generation = ++generation;
        if (kind == SYNC) o->device = arg;
        else memcpy(o->builder, (const void *)arg, sizeof o->builder);
        if (kind == WINDOW) {
            window_textures(o, arg);
            o->window.slot = -1; // the first acquire returns texture 0, as the driver does
        }
        if (kind == QUEUE) {
            o->stream = calloc(1, sizeof(Stream));
            if (!o->stream) rt_fatal("switch1: NVN queue allocation at %#" PRIx64, address);
            o->stream->next_all = all_streams, all_streams = o->stream; // debug: replay worker scan list
        }
        o->next = *p;
        *p = o;
    }
    pthread_mutex_unlock(&lock);
}

#define LIFETIME(name, kind) \
    static void name##_init(ThCtx *c, ThGuestFn fn) { lifetime(c, fn, kind, 1); } \
    static void name##_finalize(ThCtx *c, ThGuestFn fn) { lifetime(c, fn, kind, 0); }
LIFETIME(device, DEVICE)
LIFETIME(queue, QUEUE)
LIFETIME(sync, SYNC)
LIFETIME(window, WINDOW)

// The textures last set on window builders, for windows the driver does not see present.
enum { WINDOW_TEXTURES = 4 };
typedef struct {
    uint64_t builder;
    int32_t count;
    uint64_t textures[WINDOW_TEXTURES];
} WindowTextures;
static WindowTextures window_counts[64];

static WindowTextures *window_entry(uint64_t builder, int add) {
    WindowTextures *free_at = NULL;
    for (size_t i = 0; i < sizeof window_counts / sizeof *window_counts; i++) {
        if (window_counts[i].builder == builder) return &window_counts[i];
        if (!window_counts[i].builder && !free_at) free_at = &window_counts[i];
    }
    if (!add) return NULL;
    if (!free_at) rt_fatal("switch1: NVN: more than 64 window builders");
    *free_at = (WindowTextures){.builder = builder};
    return free_at;
}

static void window_textures(Object *o, uint64_t builder) {
    WindowTextures *w = window_entry(builder, 0);
    if (!w) {
        if (replacing) rt_fatal("switch1: NVN window builder %#" PRIx64 " without textures", builder);
        return;
    }
    o->window.textures = w->count;
    memcpy(o->window.texture, w->textures, sizeof w->textures);
}

int32_t nvn_window_slot(uint64_t texture) {
    if (!texture) return -1;
    pthread_mutex_lock(&lock);
    int32_t slot = -1;
    for (int b = 0; b < BUCKETS && slot < 0; b++)
        for (Object *o = objects[b]; o && slot < 0; o = o->next)
            if (o->kind == WINDOW)
                for (int32_t i = 0; i < o->window.textures; i++)
                    if (o->window.texture[i] == texture) slot = i;
    pthread_mutex_unlock(&lock);
    return slot;
}

// NVN device modes; the defaults are the driver's: depth -1..1, window origin lower left.
static volatile int depth_zero_to_one, origin_upper_left;

void nvn_device_modes(int *zero_to_one, int *upper_left) {
    *zero_to_one = depth_zero_to_one;
    *upper_left = origin_upper_left;
}

static void note_mode(volatile int *mode, const char *name, uint64_t value) {
    if (value > 1) rt_fatal("switch1: NVN %s mode %" PRIu64, name, value);
    rt_log("theseus: switch1: NVN %s mode %" PRIu64 "\n", name, value);
    *mode = (int)value;
}

void nvn_window_crop(uint64_t window, int32_t out[4]) {
    pthread_mutex_lock(&lock);
    Object *o = *lookup(window, WINDOW);
    if (o) memcpy(out, o->window.crop, sizeof o->window.crop);
    else memset(out, 0, 4 * sizeof *out);
    pthread_mutex_unlock(&lock);
}

uint64_t nvn_window_texture(uint64_t window, int32_t slot) {
    pthread_mutex_lock(&lock);
    Object *o = *lookup(window, WINDOW);
    uint64_t texture = o && slot >= 0 && slot < o->window.textures ? o->window.texture[slot] : 0;
    pthread_mutex_unlock(&lock);
    return texture;
}

static void report(uint64_t address, Stream *s, const NvnOp *op) {
    uint64_t now = pal_now_ns();
    if (!s->since) {
        s->since = now;
        s->last_waits = host_waits;
        s->last_acquires = acquires;
    }
    s->counts[op->action]++;
    s->handles += op->count;
    if (now - s->since < 1000000000) return;
    uint64_t known, unknown;
    nvn_registration_counts(&known, &unknown);
    uint64_t logs[4];
    nvn_log_counts(logs);
    rt_log("nvn ops: queue=%#" PRIx64 " serial=%" PRIu64 " %.3fs submit=%" PRIu64
            " handles=%" PRIu64 " fence=%" PRIu64 " wait=%" PRIu64 " flush=%" PRIu64
            " finish=%" PRIu64 " present=%" PRIu64 " global_host_waits=%" PRIu64
            " global_acquires=%" PRIu64 " registered=%" PRIu64 " unmatched=%" PRIu64
            " commands=%" PRIu64 " draws=%" PRIu64 " dispatches=%" PRIu64 " gaps=%" PRIu64
            " logs=%" PRIu64 " log_bytes=%" PRIu64 " sealed=%" PRIu64 " resealed=%" PRIu64 "\n",
            address, op->serial, (now - s->since) / 1e9,
            s->counts[SUBMIT], s->handles, s->counts[FENCE], s->counts[WAIT], s->counts[FLUSH],
            s->counts[FINISH], s->counts[PRESENT], host_waits - s->last_waits, acquires - s->last_acquires,
            known, unknown, s->commands, s->draws, s->dispatches, s->gaps, logs[0], logs[1], logs[2], logs[3]);
    s->commands = s->draws = s->dispatches = s->gaps = 0;
    s->last_waits = host_waits;
    s->last_acquires = acquires;
    memset(s->counts, 0, sizeof s->counts);
    s->handles = 0;
    s->since = now;
}

static void count_command(void *state, const NvnCommand *cmd, const void *payload) {
    Stream *s = state;
    if (cmd->code == NVN_Gap) {
        const NvnGap *gap = payload;
        s->gaps++;
        if (!s->warned) {
            rt_log("switch1: NVN recording incomplete before %s at %#" PRIx64
                    " (command %#" PRIx64 " -> %#" PRIx64 ", control %#" PRIx64 " -> %#" PRIx64
                    "). Maxwell still renders.\n", nvn_command_name(gap->next), cmd->pc,
                    gap->before.command, gap->after.command, gap->before.control, gap->after.control);
            s->warned = 1;
        }
        return;
    }
    s->commands++;
    switch (cmd->code) {
    case NVN_DrawArrays: case NVN_DrawArraysInstanced: case NVN_DrawElements:
    case NVN_DrawElementsBaseVertex: case NVN_DrawElementsInstanced:
    case NVN_DrawArraysIndirect: case NVN_DrawElementsIndirect: s->draws++; break;
    case NVN_DispatchCompute: case NVN_DispatchComputeIndirect: s->dispatches++; break;
    default: break;
    }
}

// Under lock on entry and return. Keep the consumer outside it. A concurrent or reentrant
// publisher can append while we deliver, but only this drainer advances the queue.
static void drain(Stream *s) {
    if (s->draining) return;
    s->draining = 1;
    while (s->head && s->head->ready) {
        Pending *node = s->head;
        NvnOp *op = &node->op;
        s->head = node->next;
        if (!s->head) s->tail = NULL;
        uint64_t d0 = pal_now_ns(); // debug
        pthread_mutex_unlock(&lock);
        if (consume_op) consume_op(op);
        if (op->logs) {
            for (int32_t i = 0; i < op->count; i++) {
                if (trace) nvn_walk(op->logs[i], count_command, s); // debug: counts only feed the trace report; the gap warning moved to the consumer visitor
                nvn_release_log(op->logs[i]);
            }
        }
        free(op->logs);
        free(op->handles);
        pthread_mutex_lock(&lock);
        __atomic_add_fetch(&prof_drain_ns, pal_now_ns() - d0, __ATOMIC_RELAXED); // debug
        s->delivered = op->serial;
        if (trace) report(op->queue, s, op);
        free(node);
    }
    s->draining = 0;
}

// debug: THESEUS_NVN_REPLAY drains on this worker instead of the publishing guest thread.
// Span was fully serial (drain 24.6 + outside 23.1 = span 47.8 ms/100f, g191) while the GPU
// idled; enqueue bounds the lag (and syncs WAIT/FINISH inline), so the worker's reads of
// guest memory trail the guest by at most replay_lag ops.
static void *replay_main(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lock);
    for (;;) {
        Stream *s = NULL;
        for (Stream *it = all_streams; it; it = it->next_all)
            if (it->head && it->head->ready && !it->draining) { s = it; break; }
        if (!s) { pthread_cond_wait(&work_cond, &lock); continue; }
        drain(s); // lock held on return, draining cleared
        pthread_cond_broadcast(&work_cond);
    }
    return NULL;
}

static void enqueue(ThCtx *c, ThGuestFn original, NvnOp op) {
    static __thread uint64_t last_out; // debug: guest-thread time outside enqueue, per publishing thread
    uint64_t e0 = pal_now_ns(); // debug
    if (last_out && e0 > last_out) __atomic_add_fetch(&prof_outside_ns, e0 - last_out, __ATOMIC_RELAXED); // debug
    op.queue = c->x[0];
    Pending *node = calloc(1, sizeof *node);
    if (!node) rt_fatal("switch1: NVN queue allocation at %#" PRIx64, c->pc);
    pthread_mutex_lock(&lock);
    Object *queue = *lookup(op.queue, QUEUE);
    if (!queue) rt_fatal("switch1: NVN operation %d on unobserved queue %#" PRIx64, op.action, op.queue);
    Stream *s = queue->stream;
    op.queue_generation = queue->generation;
    op.serial = ++s->serial;
    if (op.target) {
        Object *target = *lookup(op.target, op.action == PRESENT ? WINDOW : SYNC);
        if (target) {
            op.generation = target->generation;
            if (op.action == FENCE) {
                target->sync.queue = op.queue;
                target->sync.serial = op.serial;
            }
        }
    }
    node->op = op;
    if (s->tail) s->tail->next = node;
    else s->head = node;
    s->tail = node;
    pthread_mutex_unlock(&lock);
    if (!replacing) original(c);
    else if (op.action == WAIT) c->x[0] = 1;
    pthread_mutex_lock(&lock);
    if (op.action == WAIT) node->op.result = c->x[0];
    node->ready = 1;
    if (replay_on) { // debug: worker drains; bound its lag, and sync WAIT/FINISH before returning
        pthread_cond_broadcast(&work_cond);
        uint64_t limit = op.action == WAIT || op.action == FINISH ? op.serial
                         : op.serial > replay_lag ? op.serial - replay_lag : 0;
        uint64_t since = pal_now_ns();
        for (;;) {
            Object *q = *lookup(op.queue, QUEUE); // the stream may be retired while waiting
            if (!q || q->stream != s) break;
            uint64_t delivered = s->delivered;
            if (delivered >= limit) break;
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 50000000;
            if (ts.tv_nsec >= 1000000000) ts.tv_sec++, ts.tv_nsec -= 1000000000;
            pthread_cond_timedwait(&work_cond, &lock, &ts);
            if (pal_now_ns() - since > 3000000000ull)
                rt_fatal("switch1: NVN replay worker stuck behind op %" PRIu64 " (delivered %" PRIu64 ")", op.serial, delivered);
        }
    }
    else drain(s);
    pthread_mutex_unlock(&lock);
    last_out = pal_now_ns(); // debug
}

static void submit(ThCtx *c, ThGuestFn original) {
    NvnOp op = {.action = SUBMIT, .count = (int32_t)c->x[1]};
    if (op.count < 0) rt_fatal("switch1: NVN negative submit count at %#" PRIx64, c->pc);
    if (op.count) {
        size_t bytes = sizeof *op.handles * op.count;
        op.handles = malloc(bytes);
        if (!op.handles) rt_fatal("switch1: NVN submit allocation at %#" PRIx64, c->pc);
        memcpy(op.handles, (const void *)c->x[2], bytes);
        if (record) {
            op.logs = calloc(op.count, sizeof *op.logs);
            if (!op.logs) rt_fatal("switch1: NVN log allocation at %#" PRIx64, c->pc);
            nvn_retain_logs(op.logs, op.handles, op.count, "nvnQueueSubmitCommands", c->pc);
        }
    }
    enqueue(c, original, op);
}

static void fence(ThCtx *c, ThGuestFn original) {
    enqueue(c, original, (NvnOp){.action = FENCE, .target = c->x[1], .condition = c->x[2], .flags = c->x[3]});
}

static void queue_wait(ThCtx *c, ThGuestFn original) {
    enqueue(c, original, (NvnOp){.action = WAIT, .target = c->x[1]});
}

static void present(ThCtx *c, ThGuestFn original) {
    if (replacing) {
        static uint64_t since, presents;
        uint64_t now = pal_now_ns();
        presents++;
        if (!since) since = now;
        if (now - since >= 1000000000) {
            rt_log("nvn replace: %.1f presents/s\n", presents * 1e9 / (now - since));
            since = now;
            presents = 0;
        }
    }
    enqueue(c, original, (NvnOp){.action = PRESENT, .target = c->x[1], .slot = (int32_t)c->x[2]});
}

static void flush(ThCtx *c, ThGuestFn original) {
    enqueue(c, original, (NvnOp){.action = FLUSH});
}

static void finish(ThCtx *c, ThGuestFn original) {
    enqueue(c, original, (NvnOp){.action = FINISH});
}

static void sync_wait(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0], timeout = c->x[1];
    if (replacing) {
        // The guest-visible completion point for a fenced sync: wait until its fence has
        // been delivered (the backend serial recorded), then let the backend wait for
        // that GPU serial, without holding the lock. A best-effort drain is not enough:
        // when another thread is the drainer it delivers nothing, and the backend would
        // answer with a previous fence's serial (same generation) and complete the wait
        // early, before the fenced work ran. Delivery is FIFO per queue and the active
        // drainer needs nothing from this thread, so polling delivered is safe; help by
        // draining when nobody else is. A nonzero timeout still blocks until done (the
        // result stays ALREADY_SIGNALED because by the time the wait returns the work
        // is done); a zero timeout is a poll and answers at once below. No waiter (the
        // null backend) and a never-fenced sync keep the old immediate answer (the null
        // backend still waits for delivery, which is what makes its "signalled at
        // submission" answer true).
        uint64_t generation = 0, queue = 0;
        int fenced = 0;
        Stream *stream = NULL;
        uint64_t serial = 0;
        pthread_mutex_lock(&lock);
        Object *o = *lookup(address, SYNC);
        if (o && o->sync.queue) {
            Object *q = *lookup(o->sync.queue, QUEUE);
            if (q && q->stream) stream = q->stream, serial = o->sync.serial, generation = o->generation, queue = o->sync.queue, fenced = 1;
        }
        pthread_mutex_unlock(&lock);
        if (timeout == 0 && fenced) {
            // A zero-timeout poll answers at once (TIMEOUT_EXPIRED=2 when not ready)
            // instead of blocking: guest polling loops interleave it with other work
            // (input among it), and blocking here would starve that work. Ready means
            // the captured fence is delivered and its GPU serial has passed; with no
            // backend signaler (the null backend) delivery alone is the answer, as
            // before.
            int ready = 0;
            pthread_mutex_lock(&lock);
            Object *q = *lookup(queue, QUEUE);
            ready = q && q->stream == stream && stream->delivered >= serial;
            pthread_mutex_unlock(&lock);
            c->x[0] = ready && (!fence_signaler || fence_signaler(address, generation)) ? 0 : 2;
            pthread_mutex_lock(&lock);
            host_waits++;
            Object *o2 = *lookup(address, SYNC);
            if (o2) o2->sync.timeout = timeout, o2->sync.result = c->x[0];
            pthread_mutex_unlock(&lock);
            return;
        }
        // Wait for the fence captured at entry, not the latest: a re-fence by another
        // thread during the wait must not extend it (that chases the newest fence every
        // frame and stalls the waiter a frame at a time). The backend lookup by
        // generation may return the newer fence's serial once delivered, which only
        // waits for more finished GPU work. Bounded like the backend's label wait:
        // delivery stuck for 3 s is a bug here, not a guest wait to outlast.
        uint64_t since = pal_now_ns();
        for (;;) {
            uint64_t delivered = 0;
            if (!fenced) break;
            // Check and drain under one lock hold: the queue may be retired (stream
            // freed) between holds. drain needs the lock on entry and returns with it.
            pthread_mutex_lock(&lock);
            Object *q = *lookup(queue, QUEUE);
            if (!q || q->stream != stream) {
                pthread_mutex_unlock(&lock);
                break;
            }
            delivered = stream->delivered;
            if (delivered < serial) drain(stream); // no-op while another thread drains
            pthread_mutex_unlock(&lock);
            if (delivered >= serial) break;
            if (pal_now_ns() - since > 3000000000ull)
                rt_fatal("switch1: NVN sync fence at %#" PRIx64 " not delivered after 3 s", address);
            pal_sleep_ns(20000);
        }
        if (fenced && fence_waiter) fence_waiter(address, generation);
        c->x[0] = 0; // NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED: the wait above completed it
    } else
        original(c);
    pthread_mutex_lock(&lock);
    host_waits++;
    Object *o = *lookup(address, SYNC);
    if (o) {
        o->sync.timeout = timeout;
        o->sync.result = c->x[0];
    }
    pthread_mutex_unlock(&lock);
}

static void acquire(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0], sync = c->x[1];
    const void *slot = (const void *)c->x[2];
    if (!replacing) original(c);
    pthread_mutex_lock(&lock);
    acquires++;
    Object *o = *lookup(address, WINDOW);
    if (replacing) {
        if (!o || o->window.textures <= 0)
            rt_fatal("switch1: NVN acquire on window %#" PRIx64 " without textures", address);
        int32_t next = (o->window.slot + 1) % o->window.textures;
        memcpy((void *)slot, &next, sizeof next);
        c->x[0] = 0; // NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS
    }
    if (o) {
        o->window.result = c->x[0];
        if (!o->window.result) {
            o->window.sync = sync;
            memcpy(&o->window.slot, slot, sizeof o->window.slot);
        }
    }
    pthread_mutex_unlock(&lock);
}

static void crop(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0];
    int32_t rect[] = {c->x[1], c->x[2], c->x[3], c->x[4]};
    original(c);
    pthread_mutex_lock(&lock);
    Object *o = *lookup(address, WINDOW);
    if (o) memcpy(o->window.crop, rect, sizeof rect);
    pthread_mutex_unlock(&lock);
}

// Builders are copyable stack values without Finalize. Keep bounded observations, and
// always take a fresh snapshot at Initialize, even on a cache hit.
static struct {
    uint64_t address;
    unsigned char bytes[64];
} builders[BUCKETS];

static void builder(ThCtx *c, ThGuestFn original);

static void window_builder_textures(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0], textures = c->x[2];
    int32_t count = (int32_t)c->x[1];
    if (count < 0 || count > WINDOW_TEXTURES)
        rt_fatal("switch1: NVN window builder %#" PRIx64 " with %d textures", address, count);
    builder(c, original);
    pthread_mutex_lock(&lock);
    WindowTextures *w = window_entry(address, 1);
    w->count = count;
    memset(w->textures, 0, sizeof w->textures);
    if (count) memcpy(w->textures, (const void *)textures, count * sizeof *w->textures);
    pthread_mutex_unlock(&lock);
}

static void window_builder_active(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0];
    int32_t count = (int32_t)c->x[1];
    builder(c, original);
    pthread_mutex_lock(&lock);
    WindowTextures *w = window_entry(address, 1);
    if (count < 0 || count > w->count)
        rt_fatal("switch1: NVN window builder %#" PRIx64 " with %d of %d textures active", address, count, w->count);
    w->count = count;
    pthread_mutex_unlock(&lock);
}

static void builder(ThCtx *c, ThGuestFn original) {
    uint64_t address = c->x[0];
    original(c);
    pthread_mutex_lock(&lock);
    size_t i = (address >> 3) % BUCKETS;
    builders[i].address = address;
    memcpy(builders[i].bytes, (const void *)address, sizeof builders[i].bytes);
    pthread_mutex_unlock(&lock);
}

// For device queries and labels retain the last observation per method. Pointer arguments
// are identities only. The driver owns their contents and all return registers.
#define OBSERVE(method, fn, kind) \
    static void fn(ThCtx *c, ThGuestFn original) { \
        uint64_t address = c->x[0], a = c->x[1], b = c->x[2]; \
        original(c); \
        pthread_mutex_lock(&lock); \
        Object *o = *lookup(address, kind); \
        if (o) { \
            o->last[M_##method] = (Sample){a, b, c->x[0]}; \
        } \
        pthread_mutex_unlock(&lock); \
        if (M_##method == M_DeviceSetDepthMode) note_mode(&depth_zero_to_one, "depth", a); \
        if (M_##method == M_DeviceSetWindowOriginMode) note_mode(&origin_upper_left, "window origin", a); \
        if (M_##method == M_WindowGetPresentInterval) vi_pacing_note_interval_get((int32_t)c->x[0]); \
        if (M_##method == M_WindowSetPresentInterval) vi_pacing_note_interval_set((int32_t)a); \
    }
OBSERVATIONS(OBSERVE)

NvnAdapter nvn_ops_adapter(const char *name) {
    static const struct {
        const char *name;
        NvnAdapter fn;
    } adapters[] = {
#define ENTRY(method, fn) {"nvn" #method, fn},
#define SAMPLE(method, fn, kind) ENTRY(method, fn)
        OBSERVATIONS(SAMPLE)
        ENTRY(DeviceInitialize, device_init)
        ENTRY(DeviceFinalize, device_finalize)
        ENTRY(QueueInitialize, queue_init)
        ENTRY(QueueFinalize, queue_finalize)
        ENTRY(SyncInitialize, sync_init)
        ENTRY(SyncFinalize, sync_finalize)
        ENTRY(WindowInitialize, window_init)
        ENTRY(WindowFinalize, window_finalize)
        ENTRY(QueueSubmitCommands, submit)
        ENTRY(QueueFenceSync, fence)
        ENTRY(QueueWaitSync, queue_wait)
        ENTRY(QueueFlush, flush)
        ENTRY(QueueFinish, finish)
        ENTRY(QueuePresentTexture, present)
        ENTRY(SyncWait, sync_wait)
        ENTRY(WindowAcquireTexture, acquire)
        ENTRY(WindowSetCrop, crop)
        ENTRY(DeviceBuilderSetDefaults, builder)
        ENTRY(DeviceBuilderSetFlags, builder)
        ENTRY(QueueBuilderSetDefaults, builder)
        ENTRY(QueueBuilderSetDevice, builder)
        ENTRY(QueueBuilderSetFlags, builder)
        ENTRY(QueueBuilderSetCommandMemorySize, builder)
        ENTRY(QueueBuilderSetComputeMemorySize, builder)
        ENTRY(QueueBuilderSetControlMemorySize, builder)
        ENTRY(QueueBuilderSetQueueMemory, builder)
        ENTRY(QueueBuilderSetCommandFlushThreshold, builder)
        ENTRY(QueueBuilderGetQueueMemorySize, builder)
        ENTRY(WindowBuilderSetDefaults, builder)
        ENTRY(WindowBuilderSetDevice, builder)
        ENTRY(WindowBuilderSetNativeWindow, builder)
        ENTRY(WindowBuilderSetTextures, window_builder_textures)
        ENTRY(WindowBuilderSetNumActiveTextures, window_builder_active)
        ENTRY(WindowBuilderSetPresentInterval, builder)
    };
    for (size_t i = 0; i < sizeof adapters / sizeof *adapters; i++)
        if (!strcmp(name, adapters[i].name)) return adapters[i].fn;
    return NULL;
}
