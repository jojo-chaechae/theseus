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
typedef struct {
    uint64_t serial, delivered, commands, draws, dispatches, gaps;
    int warned;
    Pending *head, *tail;
    int draining;
    uint64_t since, counts[ACTIONS], handles, last_waits, last_acquires;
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
        int32_t slot, crop[4];
        uint32_t result;
    } window;
    Sample last[METHODS];
} Object;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Object *objects[BUCKETS];
static uint64_t generation;
static int trace, record;
static NvnConsume consume_op;
static uint64_t host_waits, acquires;

void nvn_ops_start(int trace_ops, int record_commands, NvnConsume consumer) {
    record = record_commands;
    consume_op = consumer;
    trace = trace_ops;
}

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
        if (kind == QUEUE) {
            o->stream = calloc(1, sizeof(Stream));
            if (!o->stream) rt_fatal("switch1: NVN queue allocation at %#" PRIx64, address);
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
    rt_log("nvn ops: queue=%#" PRIx64 " serial=%" PRIu64 " %.3fs submit=%" PRIu64
            " handles=%" PRIu64 " fence=%" PRIu64 " wait=%" PRIu64 " flush=%" PRIu64
            " finish=%" PRIu64 " present=%" PRIu64 " global_host_waits=%" PRIu64
            " global_acquires=%" PRIu64 " registered=%" PRIu64 " unmatched=%" PRIu64
            " commands=%" PRIu64 " draws=%" PRIu64 " dispatches=%" PRIu64 " gaps=%" PRIu64 "\n",
            address, op->serial, (now - s->since) / 1e9,
            s->counts[SUBMIT], s->handles, s->counts[FENCE], s->counts[WAIT], s->counts[FLUSH],
            s->counts[FINISH], s->counts[PRESENT], host_waits - s->last_waits, acquires - s->last_acquires,
            known, unknown, s->commands, s->draws, s->dispatches, s->gaps);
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
        pthread_mutex_unlock(&lock);
        if (consume_op) consume_op(op);
        if (op->logs) {
            for (int32_t i = 0; i < op->count; i++) {
                if (trace || !s->warned) nvn_walk(op->logs[i], count_command, s);
                nvn_release_log(op->logs[i]);
            }
        }
        free(op->logs);
        free(op->handles);
        pthread_mutex_lock(&lock);
        s->delivered = op->serial;
        if (trace) report(op->queue, s, op);
        free(node);
    }
    s->draining = 0;
}

static void enqueue(ThCtx *c, ThGuestFn original, NvnOp op) {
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
    original(c);
    pthread_mutex_lock(&lock);
    if (op.action == WAIT) node->op.result = c->x[0];
    node->ready = 1;
    drain(s);
    pthread_mutex_unlock(&lock);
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
    original(c);
    pthread_mutex_lock(&lock);
    acquires++;
    Object *o = *lookup(address, WINDOW);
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
        ENTRY(WindowBuilderSetTextures, builder)
        ENTRY(WindowBuilderSetNumActiveTextures, builder)
        ENTRY(WindowBuilderSetPresentInterval, builder)
    };
    for (size_t i = 0; i < sizeof adapters / sizeof *adapters; i++)
        if (!strcmp(name, adapters[i].name)) return adapters[i].fn;
    return NULL;
}
