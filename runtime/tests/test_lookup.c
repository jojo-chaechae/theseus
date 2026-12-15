// Built by tools/check.sh with a synthetic function table.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "theseus/pal.h"
#include "theseus/rt.h"

// The layout emitted by llvm::emit_program for @theseus_fn_table.
typedef struct {
    uint64_t addr;
    ThGuestFn fn;
} FnEntry;

static void guest_a(ThCtx *c) { c->x[0] = 0xa1; }
static void guest_b(ThCtx *c) { c->x[0] = 0xb2; }
static void guest_c(ThCtx *c) { c->x[0] = 0xc3; }
static void guest_d(ThCtx *c) { c->x[0] = 0xd4; }
static void guest_e(ThCtx *c) { c->x[0] = 0xe5; }
static void guest_f(ThCtx *c) { c->x[0] = 0xf6; }
static void native_a(ThCtx *c) { c->x[0] = 0x1a; }
static void native_b(ThCtx *c) { c->x[0] = 0x2b; }
static void native_c(ThCtx *c) { c->x[0] = 0x3c; }

// Both collision classes are covered: the old (addr >> 2) & 4095 cache aliases 0x1000/0x5000/0x9000,
// and the folded hash aliases 0x1004/0x5000/0x900c. The folded hash is not a public contract; these
// addresses also exercise distinct table entries.
const FnEntry theseus_fn_table[] = {
    {0x1000, guest_d},
    {0x1004, guest_a},
    {0x2000, guest_f},
    {0x5000, guest_c},
    {0x9000, guest_e},
    {0x900c, guest_b},
};
const uint64_t theseus_fn_count = sizeof theseus_fn_table / sizeof theseus_fn_table[0];
const uint64_t theseus_entry = 0;
const char theseus_image_path[] = "";
const uint32_t theseus_abi_version = THESEUS_ABI_VERSION;
const char theseus_miss_log[] = "";
const char *const theseus_game_settings[] = {NULL};

void rt_interp_enter(ThCtx *c) { c->pc += 1; }
void rt_interp_init(const uint8_t *image, uint64_t image_size, const char *miss_log, const void *fn_table,
                    uint64_t count) {
    (void)image;
    (void)image_size;
    (void)miss_log;
    (void)fn_table;
    (void)count;
}
uint64_t rt_interp_current(void) { return 0; }

void plat_start(ThCtx *c, uint64_t stack_top) {
    (void)c;
    (void)stack_top;
}
void plat_svc(ThCtx *c, uint32_t imm) {
    (void)c;
    (void)imm;
}
int plat_sysread(ThCtx *c, uint32_t reg, uint64_t *out) {
    (void)c;
    (void)reg;
    (void)out;
    return 0;
}
int plat_syswrite(ThCtx *c, uint32_t reg, uint64_t v) {
    (void)c;
    (void)reg;
    (void)v;
    return 0;
}

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            fprintf(stderr, "test_lookup:%d: %s\n", __LINE__, #cond);                                   \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)

static atomic_int worker_ready;
static atomic_int worker_go;
static void *worker(void *arg) {
    (void)arg;
    ThCtx ctx = {0};
    CHECK(rt_lookup(&ctx, 0x2000) == guest_f);
    atomic_store_explicit(&worker_ready, 1, memory_order_release);
    while (!atomic_load_explicit(&worker_go, memory_order_acquire)) {
    }
    CHECK(rt_lookup(&ctx, 0x2000) == native_b);
    return NULL;
}

int main(void) {
    ThCtx ctx = {0};
    ctx.pc = 0x7777;

    // Alternating old- and current-hash collision classes must not return a stale cache entry.
    CHECK(rt_lookup(&ctx, 0x1000) == guest_d);
    CHECK(ctx.pc == 0x7777);
    CHECK(rt_lookup(&ctx, 0x5000) == guest_c);
    CHECK(rt_lookup(&ctx, 0x9000) == guest_e);
    CHECK(rt_lookup(&ctx, 0x1000) == guest_d);
    CHECK(rt_lookup(&ctx, 0x1004) == guest_a);
    CHECK(rt_lookup(&ctx, 0x5000) == guest_c);
    CHECK(rt_lookup(&ctx, 0x900c) == guest_b);
    CHECK(rt_lookup(&ctx, 0x1004) == guest_a);

    // A miss returns the interpreter and records its target; repeats must keep doing so.
    const uint64_t missing = 0x12340;
    CHECK(rt_lookup(&ctx, missing) == rt_interp_enter);
    CHECK(ctx.pc == missing);
    ctx.pc = 0x7777;
    CHECK(rt_lookup(&ctx, missing) == rt_interp_enter);
    CHECK(ctx.pc == missing);

    // Replacing a hot address invalidates the cache, while rt_lookup_guest stays the original.
    CHECK(rt_lookup(&ctx, 0x1004) == guest_a);
    rt_replace(0x1004, native_a);
    CHECK(rt_lookup(&ctx, 0x1004) == native_a);
    CHECK(rt_lookup_guest(&ctx, 0x1004) == guest_a);

    // Open-addressed replacement entries that start at the same probe slot remain separate.
    rt_replace(0x5000, native_b);
    rt_replace(0x9000, native_c);
    CHECK(rt_lookup(&ctx, 0x1004) == native_a);
    CHECK(rt_lookup(&ctx, 0x5000) == native_b);
    CHECK(rt_lookup(&ctx, 0x9000) == native_c);
    rt_replace(0x1004, native_c);
    CHECK(rt_lookup(&ctx, 0x1004) == native_c);
    CHECK(rt_lookup(&ctx, 0x5000) == native_b);
    CHECK(rt_lookup(&ctx, 0x9000) == native_c);

    // A missing address gets replaced after an interpreted lookup.
    rt_replace(missing, native_a);
    CHECK(rt_lookup(&ctx, missing) == native_a);
    CHECK(rt_lookup_guest(&ctx, missing) == rt_interp_enter);

    // Every thread's warmed cache sees a replacement made by another thread.
    CHECK(rt_lookup(&ctx, 0x2000) == guest_f);
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, worker, NULL) == 0);
    while (!atomic_load_explicit(&worker_ready, memory_order_acquire)) {
    }
    rt_replace(0x2000, native_b);
    atomic_store_explicit(&worker_go, 1, memory_order_release);
    CHECK(pthread_join(thread, NULL) == 0);
    CHECK(rt_lookup(&ctx, 0x2000) == native_b);

    puts("lookup tests passed");
    return 0;
}
