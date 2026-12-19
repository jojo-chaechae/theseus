// One writer per open command buffer. Only sealed logs are visible through handles.
// A child is always an older immutable version, so recycling a handle cannot make a cycle.
#include "horizon.h"
#include "nvn_commands.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

struct NvnLog {
    _Atomic size_t refs;
    size_t used, capacity;
    unsigned char *bytes;
    unsigned depth;
    NvnCursors cursors;
};

typedef struct Entry {
    struct Entry *next;
    uint64_t key;
    NvnLog *log;
    NvnProgram *program;
} Entry;

enum { BUCKETS = 4096, MAX_DEPTH = 128 };
static Entry *recordings[BUCKETS], *sealed[BUCKETS], *programs[BUCKETS];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t revision;
static _Atomic uint64_t epoch;
static _Atomic uint64_t live_logs, live_bytes;
static int replacing; // record without the guest driver: no Maxwell methods are written

void nvn_commands_start(int replace) { replacing = replace; }
static uint64_t sealed_count, reused_handles;

// A handle is its control memory address in the low 48 bits, plus flags. Sealed handles hash
// by 256-byte line so that reused control memory can retire the handles inside it.
enum { LINE = 8 };
static uint64_t handle_address(uint64_t handle) { return handle & ((1ull << 48) - 1); }
static size_t bucket(Entry **table, uint64_t key) {
    if (table == sealed) return (handle_address(key) >> LINE) % BUCKETS;
    return ((key >> 4) ^ (key >> 16)) % BUCKETS;
}

static Entry **find(Entry **table, uint64_t key) {
    Entry **p = &table[bucket(table, key)];
    while (*p && (*p)->key != key) p = &(*p)->next;
    return p;
}

static void replace(Entry **table, uint64_t key, NvnLog *log, NvnProgram *program) {
    Entry **p = find(table, key);
    Entry *e = *p;
    if (e) {
        if (table == sealed) {
            sealed_count--;
            if (log) reused_handles++;
        }
        nvn_release_log(e->log);
        free(e->program);
        *p = e->next;
        free(e);
    }
    if (log || program) {
        e = malloc(sizeof *e);
        if (!e) rt_fatal("switch1: NVN entry allocation at %#" PRIx64, key);
        *e = (Entry){*p, key, log, program};
        *p = e;
        if (table == sealed) sealed_count++;
    }
    if (table == recordings) atomic_fetch_add(&epoch, 1);
}

void nvn_retain_logs(NvnLog **out, const uint64_t *handles, size_t count, const char *name, uint64_t pc) {
    pthread_mutex_lock(&lock);
    for (size_t i = 0; i < count; i++) {
        Entry *e = *find(sealed, handles[i]);
        if (!e) rt_fatal("switch1: %s at %#" PRIx64 ": handle %zu of %zu (%#" PRIx64 ") not recorded",
                         name, pc, i, count, handles[i]);
        out[i] = e->log;
        atomic_fetch_add_explicit(&e->log->refs, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&lock);
}

void nvn_log_counts(uint64_t out[4]) {
    pthread_mutex_lock(&lock);
    out[0] = atomic_load(&live_logs);
    out[1] = atomic_load(&live_bytes);
    out[2] = sealed_count;
    out[3] = reused_handles;
    pthread_mutex_unlock(&lock);
}

const char *nvn_command_name(NvnOpcode code) {
#define NAME(method) [NVN_##method] = "nvnCommandBuffer" #method,
    static const char *const names[] = {
        NVN_COMMANDS(NAME)
        [NVN_Gap] = "unobserved NVN commands",
        [NVN_EndRecording] = "nvnCommandBufferEndRecording",
    };
#undef NAME
    return names[code];
}

static int children(NvnOpcode code) {
    return code == NVN_CallCommands || code == NVN_CopyCommands;
}

// All records and payloads start on an 8-byte boundary.
static size_t span(uint32_t size) {
    return sizeof(NvnCommand) + (((size_t)size + 7) & ~(size_t)7);
}

static void walk(const NvnLog *log, NvnVisit visit, void *state) {
    for (size_t at = 0; at < log->used;) {
        const NvnCommand *cmd = (const void *)(log->bytes + at);
        if (children(cmd->code)) {
            NvnLog *const *logs = (const void *)(cmd + 1);
            for (size_t i = 0; i < cmd->size / sizeof *logs; i++) {
                if (visit) walk(logs[i], visit, state);
                else nvn_release_log(logs[i]);
            }
        } else if (visit) visit(state, cmd, cmd->size ? cmd + 1 : NULL);
        at += span(cmd->size);
    }
}

void nvn_walk(const NvnLog *log, NvnVisit visit, void *state) {
    if (!visit) rt_fatal("switch1: NVN walk without a consumer");
    walk(log, visit, state);
}

void nvn_release_log(NvnLog *log) {
    if (!log || atomic_fetch_sub(&log->refs, 1) != 1) return;
    if (log->depth) walk(log, NULL, NULL);
    atomic_fetch_sub(&live_logs, 1);
    atomic_fetch_sub(&live_bytes, log->capacity);
    free(log->bytes);
    free(log);
}

static NvnCursors cursors(uint64_t address) {
    NvnCursors out;
    memcpy(&out.command, (const void *)address, 8);
    memcpy(&out.control, (const void *)(address + 0x20), 8);
    return out;
}

// A title's inlined command buffer calls write commands themselves while the driver's
// nvnPrivate0 flag is set, which no log would see. Cleared, they call the driver.
static void no_inline_commands(void) {
    if (!cfg.nvn_private0) return;
    _Atomic uint32_t *flag = (_Atomic uint32_t *)(uintptr_t)cfg.nvn_private0;
    if (atomic_load_explicit(flag, memory_order_relaxed)) atomic_store_explicit(flag, 0, memory_order_relaxed);
}

static void start(uint64_t address) {
    no_inline_commands();
    NvnLog *log = calloc(1, sizeof *log);
    if (!log) rt_fatal("switch1: NVN recording allocation at %#" PRIx64, address);
    log->refs = 1;
    atomic_fetch_add(&live_logs, 1);
    log->cursors = cursors(address);
    pthread_mutex_lock(&lock);
    replace(recordings, address, log, NULL);
    pthread_mutex_unlock(&lock);
}

static void init(ThCtx *c, ThGuestFn fn) {
    uint64_t address = c->x[0];
    fn(c);
    // Some callers start emitting immediately, without a separate BeginRecording.
    if ((uint8_t)c->x[0]) start(address);
}

static void begin(ThCtx *c, ThGuestFn fn) {
    uint64_t address = c->x[0];
    fn(c);
    start(address);
}

static void finalize(ThCtx *c, ThGuestFn fn) {
    uint64_t address = c->x[0];
    fn(c);
    pthread_mutex_lock(&lock);
    replace(recordings, address, NULL, NULL);
    pthread_mutex_unlock(&lock);
}

static void forget(ThCtx *c, ThGuestFn fn) {
    uint64_t handle = c->x[1];
    fn(c);
    pthread_mutex_lock(&lock);
    replace(sealed, handle, NULL, NULL);
    pthread_mutex_unlock(&lock);
}

static void program_reset(ThCtx *c, ThGuestFn fn, int init) {
    uint64_t address = c->x[0];
    fn(c);
    if (init && !(uint8_t)c->x[0]) return;
    pthread_mutex_lock(&lock);
    replace(programs, address, NULL, NULL);
    pthread_mutex_unlock(&lock);
}

static void program_init(ThCtx *c, ThGuestFn fn) { program_reset(c, fn, 1); }
static void program_finalize(ThCtx *c, ThGuestFn fn) { program_reset(c, fn, 0); }

static void shaders(ThCtx *c, ThGuestFn fn, uint32_t stride) {
    uint64_t address = c->x[0], data = c->x[2];
    uint32_t count = c->x[1];
    fn(c);
    if (!(uint8_t)c->x[0]) return;
    if (count > 6) rt_fatal("switch1: NVN program %#" PRIx64 " has %u stages", address, count);
    NvnProgram *p = calloc(1, sizeof *p);
    if (!p) rt_fatal("switch1: NVN program allocation at %#" PRIx64, address);
    p->count = count;
    p->stride = stride;
    if (count) memcpy(p->stages, (const void *)data, count * stride);
    // The control section is the caller's to free after this call: what a launch needs is kept.
    uint64_t control;
    if (count == 1 && (memcpy(&control, (const uint8_t *)data + 8, 8), control)) {
        memcpy(p->local_size, (const uint8_t *)(uintptr_t)control + 0x748, 12);
        memcpy(&p->shared_size, (const uint8_t *)(uintptr_t)control + 0x754, 4);
        memcpy(&p->constants, (const uint8_t *)(uintptr_t)control + 0x700, 4);
    }
    pthread_mutex_lock(&lock);
    p->revision = ++revision;
    replace(programs, address, NULL, p);
    pthread_mutex_unlock(&lock);
}

static void shaders_basic(ThCtx *c, ThGuestFn fn) { shaders(c, fn, 16); }
static void shaders_ext(ThCtx *c, ThGuestFn fn) { shaders(c, fn, 24); }

static NvnLog *writer(ThCtx *c, NvnOpcode code) {
    // A valid recording has exclusive access to its buffer. Any lifecycle change invalidates
    // the per-thread shortcut, including a handoff that reuses an address on another thread.
    static _Thread_local uint64_t last, version;
    static _Thread_local NvnLog *cached;
    if (last == c->x[0] && version == atomic_load(&epoch) && cached) return cached;
    pthread_mutex_lock(&lock);
    last = c->x[0];
    version = atomic_load(&epoch);
    Entry *e = *find(recordings, last);
    if (!e) rt_fatal("switch1: %s(%#" PRIx64 ", %#" PRIx64 ") outside recording at %#" PRIx64,
                     nvn_command_name(code), last, c->x[1], c->pc);
    cached = e->log;
    pthread_mutex_unlock(&lock);
    return cached;
}

static void *append(NvnLog *log, ThCtx *c, NvnOpcode code, uint64_t size) {
    if (size > UINT32_MAX || span(size) > SIZE_MAX / 2 - log->used)
        rt_fatal("switch1: %s payload %#" PRIx64 " at %#" PRIx64, nvn_command_name(code), size, c->pc);
    size_t need = log->used + span(size);
    if (need > log->capacity) {
        size_t old = log->capacity;
        log->capacity = need < 1024 ? 2048 : need * 2;
        atomic_fetch_add(&live_bytes, log->capacity - old);
        log->bytes = realloc(log->bytes, log->capacity);
        if (!log->bytes) rt_fatal("switch1: %s allocation at %#" PRIx64, nvn_command_name(code), c->pc);
    }
    NvnCommand *cmd = (void *)(log->bytes + log->used);
    log->used = need;
    cmd->code = code;
    cmd->pc = c->pc;
    cmd->size = size;
    memcpy(cmd->x, c->x + 1, sizeof cmd->x);
    for (int i = 0; i < 4; i++) cmd->s[i] = c->vreg[i][0];
    return cmd + 1;
}

static void region(NvnRegion *dst, const uint64_t *args) {
    nvn_image(&dst->image, args[0], args[1]);
    memcpy(dst->region, (const void *)args[2], sizeof dst->region);
}

// Cursor movement between wrapped calls means the log cannot account for the stream.
// Never infer a byte range from it: storage can also have changed or wrapped around.
static void check_cursors(NvnLog *log, ThCtx *c, NvnOpcode next) {
    NvnCursors now = cursors(c->x[0]);
    if (now.command == log->cursors.command && now.control == log->cursors.control) return;
    NvnGap *gap = append(log, c, NVN_Gap, sizeof *gap);
    *gap = (NvnGap){log->cursors, now, next};
}

static void end(ThCtx *c, ThGuestFn fn) {
    uint64_t address = c->x[0];
    NvnLog *log = writer(c, NVN_EndRecording);
    if (!replacing) check_cursors(log, c, NVN_EndRecording);
    fn(c);
    pthread_mutex_lock(&lock);
    Entry *e = *find(recordings, address);
    if (!e || e->log != log) rt_fatal("switch1: NVN recording changed during EndRecording at %#" PRIx64, address);
    e->log = NULL;
    replace(recordings, address, NULL, NULL);
    replace(sealed, c->x[0], log, NULL);
    pthread_mutex_unlock(&lock);
}

// Control memory handed to a command buffer again no longer holds the commands of the
// handles inside it, so the title cannot submit them any more.
static void retire_handles(uint64_t memory, uint64_t size) {
    if (!size) return;
    uint64_t first = memory >> LINE, last = (memory + size - 1) >> LINE;
    if (last - first >= BUCKETS) first = 0, last = BUCKETS - 1; // every bucket once
    for (uint64_t line = first; line <= last; line++) {
        for (Entry **p = &sealed[line % BUCKETS]; *p;) {
            uint64_t at = handle_address((*p)->key);
            if (at < memory || at - memory >= size) {
                p = &(*p)->next;
                continue;
            }
            Entry *e = *p;
            *p = e->next;
            nvn_release_log(e->log);
            free(e);
            sealed_count--;
        }
    }
}

static void add_memory(ThCtx *c, ThGuestFn fn);

static void add_control(ThCtx *c, ThGuestFn fn) {
    uint64_t memory = c->x[1], size = c->x[2];
    pthread_mutex_lock(&lock);
    retire_handles(memory, size);
    pthread_mutex_unlock(&lock);
    add_memory(c, fn);
}

static void add_memory(ThCtx *c, ThGuestFn fn) {
    uint64_t address = c->x[0];
    fn(c);
    pthread_mutex_lock(&lock);
    Entry *e = *find(recordings, address);
    if (e) e->log->cursors = cursors(address);
    pthread_mutex_unlock(&lock);
}

static void emit(NvnLog *log, ThCtx *c, NvnOpcode code) {
    const uint64_t *x = c->x;
    uint64_t ptr = 0, size = 0;
    switch (code) {
    case NVN_CallCommands: case NVN_CopyCommands: {
        uint32_t count = x[1];
        NvnLog **logs = append(log, c, code, sizeof *logs * count);
        nvn_retain_logs(logs, (const uint64_t *)x[2], count, nvn_command_name(code), c->pc);
        for (uint32_t i = 0; i < count; i++) {
            if (logs[i]->depth >= MAX_DEPTH)
                rt_fatal("switch1: %s nesting over %d at %#" PRIx64, nvn_command_name(code), MAX_DEPTH, c->pc);
            if (log->depth <= logs[i]->depth) log->depth = logs[i]->depth + 1;
        }
        return;
    }
    case NVN_BindProgram: {
        NvnProgram *p = append(log, c, code, sizeof *p);
        pthread_mutex_lock(&lock);
        Entry *e = *find(programs, x[1]);
        *p = e ? *e->program : (NvnProgram){0};
        pthread_mutex_unlock(&lock);
        return;
    }
    case NVN_SetRenderTargets: {
        uint32_t count = x[1];
        if (count > 8) rt_fatal("switch1: %s count %u at %#" PRIx64, nvn_command_name(code), count, c->pc);
        NvnImage *images = append(log, c, code, (count + 1) * sizeof *images);
        const uint64_t *colors = (const void *)x[2], *views = (const void *)x[3];
        for (uint32_t i = 0; i < count; i++) nvn_image(images + i, colors[i], views ? views[i] : 0);
        for (uint32_t i = 0; i < count && views; i++) { // debug
            static uint64_t seen[64]; static int n;
            int found = 0;
            for (int k = 0; k < n; k++) found |= seen[k] == colors[i];
            if (found || n >= 64 || !views[i]) continue;
            seen[n++] = colors[i];
            const uint32_t *v = (const void *)views[i];
            rt_log("theseus: switch1: view of target %#" PRIx64 " format %#x: %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                   colors[i], *(const uint32_t *)(images[i].builder + 0x38), v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]);
        }
        nvn_image(images + count, x[4], x[5]);
        return;
    }
    case NVN_CopyTextureToTexture: {
        NvnRegion *regions = append(log, c, code, 2 * sizeof *regions);
        region(regions, x + 1);
        region(regions + 1, x + 4);
        return;
    }
    case NVN_CopyBufferToTexture: case NVN_CopyTextureToBuffer:
        region(append(log, c, code, sizeof(NvnRegion)), x + (code == NVN_CopyBufferToTexture ? 2 : 1));
        return;
    case NVN_ClearTexture: {
        NvnRegion *dst = append(log, c, code, sizeof *dst + 16);
        region(dst, x + 1);
        memcpy(dst + 1, (const void *)x[4], 16);
        return;
    }
    case NVN_BindBlendState: case NVN_BindDepthStencilState: ptr = x[1]; size = 8; break;
    case NVN_BindMultisampleState: ptr = x[1]; size = 24; break;
    case NVN_BindPolygonState: case NVN_BindChannelMaskState: case NVN_BindColorState:
        ptr = x[1]; size = 4; break;
    case NVN_BindVertexAttribState: ptr = x[2]; size = 4ull * (uint32_t)x[1]; break;
    case NVN_BindVertexStreamState: ptr = x[2]; size = 8ull * (uint32_t)x[1]; break;
    case NVN_BindVertexBuffers: case NVN_SetViewports: case NVN_SetScissors:
        ptr = x[3]; size = 16ull * (uint32_t)x[2]; break;
    case NVN_SetDepthRanges: ptr = x[3]; size = 8ull * (uint32_t)x[2]; break;
    case NVN_BindUniformBuffers: case NVN_BindStorageBuffers:
        ptr = x[4]; size = 16ull * (uint32_t)x[3]; break;
    case NVN_BindTextures: case NVN_BindImages: case NVN_BindSeparateTextures: case NVN_BindSeparateSamplers:
        ptr = x[4]; size = 8ull * (uint32_t)x[3]; break;
    case NVN_ClearColor: case NVN_ClearColori: case NVN_ClearColorui: ptr = x[2]; size = 16; break;
    case NVN_SetBlendColor: ptr = x[1]; size = 16; break;
    case NVN_UpdateUniformBuffer: ptr = x[5]; size = x[4]; break;
    default: break; // Scalar and live address operands, including BindTexturesDeferred.
    }
    void *payload = append(log, c, code, size);
    if (size) memcpy(payload, (const void *)ptr, size);
}

static void record(ThCtx *c, ThGuestFn fn, NvnOpcode code) {
    uint64_t address = c->x[0];
    NvnLog *log = writer(c, code);
    if (replacing) {
        emit(log, c, code);
        return;
    }
    check_cursors(log, c, code);
    emit(log, c, code);
    fn(c);
    log->cursors = cursors(address);
}

#define WRAPPER(method) \
    static void record_##method(ThCtx *c, ThGuestFn fn) { record(c, fn, NVN_##method); }
NVN_COMMANDS(WRAPPER)

static void guest_value(ThCtx *c, ThGuestFn fn) { fn(c); }

NvnAdapter nvn_command_adapter(const char *name) {
#define COMMAND(method) if (!strcmp(name, "nvnCommandBuffer" #method)) return record_##method;
    NVN_COMMANDS(COMMAND)
    if (!strcmp(name, "nvnCommandBufferInitialize")) return init;
    if (!strcmp(name, "nvnCommandBufferBeginRecording")) return begin;
    if (!strcmp(name, "nvnCommandBufferEndRecording")) return end;
    if (!strcmp(name, "nvnCommandBufferFinalize")) return finalize;
    if (!strcmp(name, "nvnDeviceFinalizeCommandHandle")) return forget;
    if (!strcmp(name, "nvnProgramInitialize")) return program_init;
    if (!strcmp(name, "nvnProgramFinalize")) return program_finalize;
    if (!strcmp(name, "nvnProgramSetShaders")) return shaders_basic;
    if (!strcmp(name, "nvnProgramSetShadersExt")) return shaders_ext;
    // The driver accounts for command and control memory, including reentrant refill callbacks.
    if (!strcmp(name, "nvnCommandBufferAddControlMemory")) return add_control;
    if (!strcmp(name, "nvnCommandBufferAddCommandMemory")) return add_memory;
    if (strstr(name, "StateSet") || !strncmp(name, "nvnCommandBufferGet", 19) ||
        !strcmp(name, "nvnCommandBufferSetDebugLabel") || !strcmp(name, "nvnCommandBufferSetMemoryCallback") ||
        !strcmp(name, "nvnCommandBufferSetMemoryCallbackData") ||
        !strcmp(name, "nvnCommandBufferSetCommandMemoryCallbackEnabled")) return guest_value;
    return NULL;
}
