// From the repository root, compile with
// clang -I runtime/include packs/source/switch1/{tests/nvn,runtime/nvn_trace,runtime/nvn_resources}.c -pthread -o /tmp/test-nvn
#include "../runtime/horizon.h"
#include "../runtime/nvn_ops.c"
#include <assert.h>

_Noreturn void rt_fatal(const char *fmt, ...) {
    fprintf(stderr, "%s\n", fmt);
    abort();
}

static unsigned calls;
static uint64_t handles[] = {0x100000001, 0x200000002};

static void guest(ThCtx *c) {
    calls++;
    memset(c->x, 0, sizeof c->x);
    c->x[0] = 1;
}

static void consume(ThCtx *c) {
    handles[0] = 0;
    guest(c);
}

static void fail(ThCtx *c) {
    guest(c);
    c->x[0] = 0;
}

static void invoke(const char *name, uint64_t a, uint64_t b, uint64_t d, ThGuestFn fn) {
    ThCtx c = {.x = {a, b, d, 7}};
    unsigned before = calls;
    NvnAdapter adapter = nvn_ops_adapter(name);
    assert(adapter);
    adapter(&c, fn);
    assert(calls == before + 1 && c.x[0] == (fn != fail));
}

// Exercise both stages of lookup with synthetic guest addresses. The original clobbers its
// argument registers, so names and object keys must be captured before dispatch.
Config cfg = {.nvn_bootstrap = 4};
static ThGuestFn replacements[4];

void rt_replace(uint64_t addr, ThGuestFn fn) {
    assert(addr && addr <= 12 && !(addr % 4) && !replacements[addr / 4]);
    replacements[addr / 4] = fn;
}

static void bootstrap_guest(ThCtx *c) {
    c->x[0] = 8;
}

static void get_proc_guest(ThCtx *c) {
    c->x[0] = c->x[2];
    c->x[1] = 0;
}

ThGuestFn rt_lookup_guest(ThCtx *c, uint64_t addr) {
    (void)c;
    if (addr == 4) return bootstrap_guest;
    if (addr == 8) return get_proc_guest;
    assert(addr == 12);
    return guest;
}

void rt_interp_enter(ThCtx *c) {
    (void)c;
    abort();
}

static void dispatch(void) {
    unsetenv("THESEUS_TRACE_NVN");
    unsetenv("THESEUS_TRACE_NVN_OPS");
    nvn_start();
    ThCtx c = {.x = {(uintptr_t)"nvnDeviceGetProcAddress"}};
    replacements[1](&c);
    assert(c.x[0] == 8);
    c.x[1] = (uintptr_t)"nvnQueueFinish";
    replacements[2](&c);
    assert(!c.x[0]);
    c.x[1] = (uintptr_t)"nvnUnknown";
    c.x[2] = 16;
    replacements[2](&c);
    assert(c.x[0] == 16);
    for (int i = 0; i < 2; i++) {
        c.x[1] = (uintptr_t)"nvnSyncInitialize";
        c.x[2] = 12;
        replacements[2](&c);
        assert(c.x[0] == 12);
    }
    c.x[0] = 9;
    c.x[1] = 42;
    replacements[3](&c);
    assert(c.x[0] == 1 && (*lookup(9, SYNC))->device == 42);
    invoke("nvnSyncFinalize", 9, 0, 0, guest);
}

int main(void) {
    dispatch();
    unsigned char desc[64] = {42};
    uint64_t builder_addr = (uintptr_t)desc;
    assert(!nvn_ops_adapter("nvnUnknown"));
    invoke("nvnQueueBuilderSetDefaults", builder_addr, 0, 0, guest);
    size_t index = (builder_addr >> 3) % BUCKETS;
    assert(builders[index].address == builder_addr && builders[index].bytes[0] == 42);
    invoke("nvnQueueInitialize", 1, builder_addr, 0, fail);
    assert(!*lookup(1, QUEUE));
    invoke("nvnQueueInitialize", 1, builder_addr, 0, guest);
    invoke("nvnQueueInitialize", 2, builder_addr, 0, guest);
    invoke("nvnSyncInitialize", 3, 4, 0, guest);
    invoke("nvnWindowInitialize", 4, builder_addr, 0, guest);
    invoke("nvnSyncWait", 3, UINT64_MAX, 0, guest);
    assert((*lookup(3, SYNC))->sync.timeout == UINT64_MAX && (*lookup(3, SYNC))->sync.result == 1);
    int32_t slot = 2;
    invoke("nvnWindowAcquireTexture", 4, 3, (uintptr_t)&slot, fail); // zero indicates success
    invoke("nvnWindowAcquireTexture", 4, 3, 0, guest); // failure must not dereference x2
    Object *w = *lookup(4, WINDOW);
    assert(w->window.slot == 2 && w->window.sync == 3 && w->window.result == 1);
    desc[0] = 0;
    Object *q = *lookup(1, QUEUE);
    assert(q->builder[0] == 42);
    Stream *s = q->stream;
    invoke("nvnQueueSubmitCommands", 1, 2, (uintptr_t)handles, consume);
    assert(s->history[0].count == 2 && s->history[0].handles[0] == 0x100000001);
    invoke("nvnQueueFenceSync", 1, 3, 5, guest);
    assert(s->history[1].condition == 5 && s->history[1].flags == 7);
    assert((*lookup(3, SYNC))->sync.serial == 2);
    invoke("nvnQueueWaitSync", 2, 3, 0, fail);
    assert((*lookup(2, QUEUE))->stream->serial == 1);
    assert(!(*lookup(2, QUEUE))->stream->history[0].result);
    invoke("nvnQueuePresentTexture", 1, 4, 2, guest);
    assert(s->history[2].slot == 2 && s->history[2].generation == (*lookup(4, WINDOW))->generation);
    invoke("nvnQueueFinish", 1, 0, 0, guest);
    assert(s->serial == 4 && s->history[3].action == FINISH);
    for (int i = 0; i < HISTORY; i++) invoke("nvnQueueFlush", 1, 0, 0, guest);
    assert(s->history[0].serial == HISTORY + 1 && !s->history[0].handles);
    uint64_t old = q->generation;
    invoke("nvnQueueFinalize", 1, 0, 0, guest);
    assert(!*lookup(1, QUEUE));
    invoke("nvnQueueInitialize", 1, builder_addr, 0, guest);
    assert((*lookup(1, QUEUE))->generation != old && !(*lookup(1, QUEUE))->stream->serial);
    invoke("nvnQueueFinalize", 1, 0, 0, guest);
    invoke("nvnQueueFinalize", 2, 0, 0, guest);
    invoke("nvnSyncFinalize", 3, 0, 0, guest);
    invoke("nvnWindowFinalize", 4, 0, 0, guest);
}
