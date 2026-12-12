// NVN call trace (THESEUS_TRACE_NVN=1): which NVN functions the title calls, how often, for how
// long and from how many threads. A title gets NVN's functions by name from nvnBootstrapLoader and
// nvnDeviceGetProcAddress and calls them through the addresses those return; each address handed
// out is replaced (rt_replace) by a wrapper that counts and times the call. Every 10 seconds the
// counts of that interval go to stderr, the most time first. Times include whatever the function
// calls, a callback into the title too. NVN's calls to its own functions are not counted.
#define _GNU_SOURCE
#include "horizon.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PROCS 1000
#define REPORT_SECS 10

typedef struct {
    uint64_t addr;
    char name[64];
    _Atomic(ThGuestFn) fn; // the guest function, once it is known to be lifted
    _Atomic uint64_t calls, ns;
    _Atomic uint64_t thread; // the first caller's thread, ~0 once another thread called
    uint64_t last_calls, last_ns; // the reporter's totals at its last report
} Proc;

static Proc procs[PROCS];
static _Atomic uint32_t nprocs;
static pthread_mutex_t procs_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t get_proc_addr; // nvnDeviceGetProcAddress

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static ThGuestFn guest(ThCtx *c, Proc *p) {
    ThGuestFn fn = atomic_load_explicit(&p->fn, memory_order_relaxed);
    if (fn) return fn;
    fn = rt_lookup_guest(c, p->addr);
    if (fn != rt_interp_enter) atomic_store_explicit(&p->fn, fn, memory_order_relaxed);
    return fn;
}

static void call(ThCtx *c, uint32_t i) {
    Proc *p = &procs[i];
    uint64_t me = (uint64_t)pthread_self(), first = atomic_load_explicit(&p->thread, memory_order_relaxed);
    if (!first) atomic_compare_exchange_strong(&p->thread, &first, me);
    else if (first != me && first != ~0ull) atomic_store_explicit(&p->thread, ~0ull, memory_order_relaxed);
    uint64_t t = now_ns();
    guest(c, p)(c);
    atomic_fetch_add_explicit(&p->ns, now_ns() - t, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->calls, 1, memory_order_relaxed);
}

// One wrapper per traced function: w1000 .. w1999 call call(c, 0 .. 999).
#define W(n) static void w##n(ThCtx *c) { call(c, n - 1000); }
#define W10(p) W(p##0) W(p##1) W(p##2) W(p##3) W(p##4) W(p##5) W(p##6) W(p##7) W(p##8) W(p##9)
#define W100(p) W10(p##0) W10(p##1) W10(p##2) W10(p##3) W10(p##4) W10(p##5) W10(p##6) W10(p##7) W10(p##8) W10(p##9)
W100(10) W100(11) W100(12) W100(13) W100(14) W100(15) W100(16) W100(17) W100(18) W100(19)
#undef W
#define W(n) w##n,
static const ThGuestFn wrappers[PROCS] = {
    W100(10) W100(11) W100(12) W100(13) W100(14) W100(15) W100(16) W100(17) W100(18) W100(19)
};
#undef W
#undef W10
#undef W100

static void get_proc(ThCtx *c);

// A name NVN answered with an address: trace calls to it.
static void handed_out(const char *name, uint64_t addr) {
    if (!addr) return;
    if (!strcmp(name, "nvnDeviceGetProcAddress")) {
        uint64_t none = 0;
        if (atomic_compare_exchange_strong(&get_proc_addr, &none, addr)) rt_replace(addr, get_proc);
        else if (none != addr) rt_fatal("switch1: NVN trace: a second nvnDeviceGetProcAddress at %#llx", (unsigned long long)addr);
        return;
    }
    pthread_mutex_lock(&procs_lock);
    uint32_t n = atomic_load(&nprocs);
    for (uint32_t i = 0; i < n; i++) {
        if (procs[i].addr == addr) {
            pthread_mutex_unlock(&procs_lock);
            return;
        }
    }
    if (n == PROCS) rt_fatal("switch1: NVN trace: more than %d functions", PROCS);
    procs[n].addr = addr;
    snprintf(procs[n].name, sizeof procs[n].name, "%s", name);
    rt_replace(addr, wrappers[n]);
    atomic_store(&nprocs, n + 1);
    pthread_mutex_unlock(&procs_lock);
}

static void name_of(char *out, size_t size, uint64_t guest_ptr) {
    snprintf(out, size, "%s", guest_ptr ? (const char *)(uintptr_t)guest_ptr : "(null)");
}

// nvnBootstrapLoader(name)
static void bootstrap(ThCtx *c) {
    char name[64];
    name_of(name, sizeof name, c->x[0]);
    rt_lookup_guest(c, cfg.nvn_bootstrap)(c);
    handed_out(name, c->x[0]);
}

// nvnDeviceGetProcAddress(device, name)
static void get_proc(ThCtx *c) {
    char name[64];
    name_of(name, sizeof name, c->x[1]);
    rt_lookup_guest(c, atomic_load(&get_proc_addr))(c);
    handed_out(name, c->x[0]);
}

// The reporter's counts for the last interval, and its order.
static uint64_t interval_calls[PROCS], interval_ns[PROCS];
static uint32_t order[PROCS];

static int by_ns(const void *a, const void *b) {
    uint64_t x = interval_ns[*(const uint32_t *)a], y = interval_ns[*(const uint32_t *)b];
    return x < y ? 1 : x > y ? -1 : 0;
}

static void *report(void *arg) {
    (void)arg;
    for (;;) {
        sleep(REPORT_SECS);
        uint32_t n = atomic_load(&nprocs), m = 0;
        uint64_t total_calls = 0, total_ns = 0;
        for (uint32_t i = 0; i < n; i++) {
            Proc *p = &procs[i];
            uint64_t c = atomic_load_explicit(&p->calls, memory_order_relaxed);
            uint64_t t = atomic_load_explicit(&p->ns, memory_order_relaxed);
            interval_calls[i] = c - p->last_calls;
            interval_ns[i] = t - p->last_ns;
            p->last_calls = c;
            p->last_ns = t;
            total_calls += interval_calls[i];
            total_ns += interval_ns[i];
            if (interval_calls[i]) order[m++] = i;
        }
        qsort(order, m, sizeof *order, by_ns);
        fprintf(stderr, "nvn: %u functions handed out, %u called: %.0f calls/s, %.1f ms/s\n", n, m,
                (double)total_calls / REPORT_SECS, (double)total_ns / 1e6 / REPORT_SECS);
        for (uint32_t k = 0; k < m; k++) {
            uint32_t i = order[k];
            fprintf(stderr, "nvn: %10.0f/s %8.2f us %7.2f ms/s %s %s\n", (double)interval_calls[i] / REPORT_SECS,
                    (double)interval_ns[i] / 1e3 / (double)interval_calls[i], (double)interval_ns[i] / 1e6 / REPORT_SECS,
                    atomic_load(&procs[i].thread) == ~0ull ? "mt" : "  ", procs[i].name);
        }
    }
    return NULL;
}

void nvn_trace_start(void) {
    if (!getenv("THESEUS_TRACE_NVN")) return;
    if (!cfg.nvn_bootstrap) rt_fatal("switch1: THESEUS_TRACE_NVN: the title has no nvnBootstrapLoader");
    rt_replace(cfg.nvn_bootstrap, bootstrap);
    pthread_t t;
    if (pthread_create(&t, NULL, report, NULL)) rt_fatal("switch1: NVN trace: no reporter thread");
    pthread_detach(t);
}
