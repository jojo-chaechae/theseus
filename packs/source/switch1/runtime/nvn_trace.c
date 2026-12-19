// NVN dispatch through the addresses returned by the guest loader. Resolve names once, at
// lookup. Only registered functions take a detour unless THESEUS_TRACE_NVN times all calls.
#define _GNU_SOURCE
#include "horizon.h"
#include "nvn.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PROCS 1000
#define REPORT_SECS 10

static int trace;
static int record;
static void get_proc(ThCtx *c, ThGuestFn original);
static void call_adapter(ThCtx *c, uint32_t i);

// An adapter saves its typed arguments from ThCtx before calling original(c). The result
// registers belong to the guest and may also be set by an adapter replacing the call.
static NvnAdapter adapter_for(const char *name) {
    if (!strcmp(name, "nvnDeviceGetProcAddress")) return get_proc;
    if (record) {
        NvnAdapter adapter = nvn_resource_adapter(name);
        if (adapter) return adapter;
        adapter = nvn_command_adapter(name);
        if (adapter) return adapter;
    }
    return nvn_ops_adapter(name);
}

typedef struct {
    NvnAdapter adapter;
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


static uint64_t now_ns(void) { return pal_now_ns(); }

#define PERF_NVN 64
typedef struct {
    const char *name;
    uint64_t calls, ns;
} PerfNvn;
static PerfNvn perf_nvn[PERF_NVN];

void perf_nvn_note(const char *name, uint64_t ns) {
    for (int i = 0; i < PERF_NVN; i++) {
        if (!perf_nvn[i].name) {
            perf_nvn[i].name = name;
            perf_nvn[i].calls = 1;
            perf_nvn[i].ns = ns;
            return;
        }
        if (!strcmp(perf_nvn[i].name, name)) {
            perf_nvn[i].calls++;
            perf_nvn[i].ns += ns;
            return;
        }
    }
}

void perf_nvn_dump(void) {
    PerfNvn top[10] = {{0}};
    for (int i = 0; i < PERF_NVN; i++) {
        if (!perf_nvn[i].calls) continue;
        for (int k = 0; k < 10; k++)
            if (perf_nvn[i].ns > top[k].ns) {
                for (int j = 9; j > k; j--) top[j] = top[j - 1];
                top[k] = perf_nvn[i];
                break;
            }
        perf_nvn[i] = (PerfNvn){0};
    }
    for (int k = 0; k < 10 && top[k].calls; k++)
        rt_log("[nvn] %-30s calls=%llu time=%.1fms\n", top[k].name, (unsigned long long)top[k].calls, top[k].ns / 1e6);
}

static ThGuestFn guest(ThCtx *c, Proc *p) {
    ThGuestFn fn = atomic_load_explicit(&p->fn, memory_order_relaxed);
    if (fn) return fn;
    fn = rt_lookup_guest(c, p->addr);
    if (fn != rt_interp_enter) atomic_store_explicit(&p->fn, fn, memory_order_relaxed);
    return fn;
}

// An adapter that replaces the guest function never runs its return, so return here: lifted
// callers check c->pc against their return address.
static void call(ThCtx *c, uint32_t i) {
    uint64_t ret = c->x[30];
    call_adapter(c, i);
    c->pc = ret;
}

static void call_adapter(ThCtx *c, uint32_t i) {
    Proc *p = &procs[i];
    ThGuestFn original = guest(c, p);
    if (!p->adapter && record && !strncmp(p->name, "nvnCommandBuffer", 16))
        rt_fatal("switch1: unrecorded %s at %#llx args %#llx %#llx %#llx %#llx %#llx %#llx %#llx %#llx",
                 p->name, (unsigned long long)c->pc, (unsigned long long)c->x[0], (unsigned long long)c->x[1],
                 (unsigned long long)c->x[2], (unsigned long long)c->x[3], (unsigned long long)c->x[4],
                 (unsigned long long)c->x[5], (unsigned long long)c->x[6], (unsigned long long)c->x[7]);
    if (!trace) {
        if (perf_active() && perf_main_thread()) {
            uint64_t t = now_ns();
            p->adapter(c, original);
            perf_nvn_note(p->name, now_ns() - t);
        } else {
            p->adapter(c, original);
        }
        return;
    }
    uint64_t me = (uint64_t)pthread_self(), first = atomic_load_explicit(&p->thread, memory_order_relaxed);
    if (!first) atomic_compare_exchange_strong(&p->thread, &first, me);
    else if (first != me && first != ~0ull) atomic_store_explicit(&p->thread, ~0ull, memory_order_relaxed);
    uint64_t t = now_ns();
    if (p->adapter) p->adapter(c, original);
    else original(c);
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

static void handed_out(const char *name, uint64_t addr) {
    if (!addr) return;
    static int list = -1;
    if (list < 0) list = getenv("THESEUS_NVN_PROCS") != NULL;
    if (list) rt_log("nvn proc %#llx %s\n", (unsigned long long)addr, name);
    NvnAdapter adapter = adapter_for(name);
    if (!adapter && !trace && !(record && !strncmp(name, "nvnCommandBuffer", 16))) return;
    pthread_mutex_lock(&procs_lock);
    uint32_t n = atomic_load(&nprocs);
    for (uint32_t i = 0; i < n; i++) {
        if (procs[i].addr == addr) {
            if (adapter != procs[i].adapter)
                rt_fatal("switch1: NVN aliases %s and %s at %#llx need different adapters",
                         procs[i].name, name, (unsigned long long)addr);
            pthread_mutex_unlock(&procs_lock);
            return;
        }
    }
    if (n == PROCS) rt_fatal("switch1: NVN: more than %d functions", PROCS);
    procs[n].adapter = adapter;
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
static void get_proc(ThCtx *c, ThGuestFn original) {
    char name[64];
    name_of(name, sizeof name, c->x[1]);
    original(c);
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
        rt_log("nvn: %u functions handed out, %u called: %.0f calls/s, %.1f ms/s\n", n, m,
                (double)total_calls / REPORT_SECS, (double)total_ns / 1e6 / REPORT_SECS);
        for (uint32_t k = 0; k < m; k++) {
            uint32_t i = order[k];
            rt_log("nvn: %10.0f/s %8.2f us %7.2f ms/s %s %s\n", (double)interval_calls[i] / REPORT_SECS,
                    (double)interval_ns[i] / 1e3 / (double)interval_calls[i], (double)interval_ns[i] / 1e6 / REPORT_SECS,
                    atomic_load(&procs[i].thread) == ~0ull ? "mt" : "  ", procs[i].name);
        }
    }
    return NULL;
}

void nvn_start(void) {
    trace = getenv("THESEUS_TRACE_NVN") != NULL;
    // THESEUS_NVN_REPLACE=null|gnm: commands and queue operations bypass the guest driver and
    // go to that backend.
    const char *backend = getenv("THESEUS_NVN_REPLACE");
    int replace = backend != NULL;
    NvnConsume consume = NULL;
    if (replace) {
        if (!strcmp(backend, "null")) consume = nvn_null_consume;
        else if (!strcmp(backend, "gnm")) consume = nvn_gnm_consume;
        else rt_fatal("switch1: THESEUS_NVN_REPLACE=%s: the backends are null and gnm", backend);
    }
    record = replace || getenv("THESEUS_NVN_RECORD") != NULL;
    int ops = getenv("THESEUS_TRACE_NVN_OPS") != NULL;
    if (!trace && !ops && !record && !cfg.nvn_bootstrap) return;
    nvn_commands_start(replace);
    nvn_ops_start(ops, record, replace, consume);
    if (consume == nvn_gnm_consume) nvn_ops_fence_waiter(nvn_gnm_fence_wait), nvn_ops_fence_signaler(nvn_gnm_fence_signaled);
    if (!cfg.nvn_bootstrap) rt_fatal("switch1: NVN trace: the title has no nvnBootstrapLoader");
    rt_replace(cfg.nvn_bootstrap, bootstrap);
    if (!trace) return;
    pthread_t t;
    if (pthread_create(&t, NULL, report, NULL)) rt_fatal("switch1: NVN trace: no reporter thread");
    pthread_detach(t);
}
