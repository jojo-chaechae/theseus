// Source platform pack "switch1": the Horizon OS layer the title's code runs on. So far the
// process start, memory and threads; other supervisor calls are named and refused until each is
// implemented.
#include "theseus/rt.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

// Horizon's pseudo-handles.
enum {
    H_CURRENT_THREAD = 0xffff8000,
    H_CURRENT_PROCESS = 0xffff8001,
};

static const char *const svc_names[0x80] = {
    [0x01] = "SetHeapSize", [0x02] = "SetMemoryPermission", [0x03] = "SetMemoryAttribute",
    [0x04] = "MapMemory", [0x05] = "UnmapMemory", [0x06] = "QueryMemory", [0x07] = "ExitProcess",
    [0x08] = "CreateThread", [0x09] = "StartThread", [0x0a] = "ExitThread", [0x0b] = "SleepThread",
    [0x0c] = "GetThreadPriority", [0x0d] = "SetThreadPriority", [0x0e] = "GetThreadCoreMask",
    [0x0f] = "SetThreadCoreMask", [0x10] = "GetCurrentProcessorNumber", [0x11] = "SignalEvent",
    [0x12] = "ClearEvent", [0x13] = "MapSharedMemory", [0x14] = "UnmapSharedMemory",
    [0x15] = "CreateTransferMemory", [0x16] = "CloseHandle", [0x17] = "ResetSignal",
    [0x18] = "WaitSynchronization", [0x19] = "CancelSynchronization", [0x1a] = "ArbitrateLock",
    [0x1b] = "ArbitrateUnlock", [0x1c] = "WaitProcessWideKeyAtomic", [0x1d] = "SignalProcessWideKey",
    [0x1e] = "GetSystemTick", [0x1f] = "ConnectToNamedPort", [0x20] = "SendSyncRequestLight",
    [0x21] = "SendSyncRequest", [0x22] = "SendSyncRequestWithUserBuffer",
    [0x23] = "SendAsyncRequestWithUserBuffer", [0x24] = "GetProcessId", [0x25] = "GetThreadId",
    [0x26] = "Break", [0x27] = "OutputDebugString", [0x28] = "ReturnFromException", [0x29] = "GetInfo",
    [0x2a] = "FlushEntireDataCache", [0x2b] = "FlushDataCache", [0x2c] = "MapPhysicalMemory",
    [0x2d] = "UnmapPhysicalMemory", [0x2e] = "GetDebugFutureThreadInfo", [0x2f] = "GetLastThreadInfo",
    [0x30] = "GetResourceLimitLimitValue", [0x31] = "GetResourceLimitCurrentValue",
    [0x32] = "SetThreadActivity", [0x33] = "GetThreadContext3", [0x34] = "WaitForAddress",
    [0x35] = "SignalToAddress", [0x36] = "SynchronizePreemptionState", [0x40] = "CreateSession",
    [0x41] = "AcceptSession", [0x43] = "ReplyAndReceive", [0x44] = "ReplyAndReceiveWithUserBuffer",
    [0x45] = "CreateEvent", [0x4b] = "CreateCodeMemory", [0x4c] = "ControlCodeMemory",
    [0x51] = "MapTransferMemory", [0x52] = "UnmapTransferMemory", [0x6f] = "GetSystemInfo",
    [0x70] = "CreatePort", [0x77] = "MapProcessCodeMemory",
};

// ---- build-time settings ---------------------------------------------------------------
// theseus_platform_config, written by the loader (packs/source/switch1/src/title.rs,
// Title::platform_config).
typedef struct {
    char magic[4]; // "TSW1"
    uint32_t version;
    uint64_t program_id;
    uint32_t main_stack_size;
    uint8_t main_priority, main_core, address_space, is_64bit;
    uint32_t system_resource_size;
    uint32_t pad;
} Config;
_Static_assert(sizeof(Config) == 32, "Config layout");

static Config cfg;

// ---- address space ---------------------------------------------------------------------
// The 39-bit layout, fixed (no ASLR). Guest addresses are host addresses, so every region is
// mapped at these addresses in the host process.
#define ASPACE_END (1ull << 39)
#define CODE_BASE 0x8000000ull
#define ALIAS_BASE 0x1000000000ull
#define ALIAS_SIZE 0x1000000000ull
#define HEAP_BASE 0x2000000000ull
#define HEAP_SIZE 0x180000000ull
#define STACK_BASE 0x2200000000ull
#define STACK_SIZE 0x80000000ull
#define TLS_BASE 0x2300000000ull
// Applications see this much memory in their pool.
#define TOTAL_MEMORY 0xcd500000ull

// Horizon memory states (svc::MemoryState, low byte) and permissions.
enum {
    MS_FREE = 0x00,
    MS_CODE = 0x03,
    MS_CODE_DATA = 0x04,
    MS_NORMAL = 0x05,
    MS_STACK = 0x0b,
    MS_THREAD_LOCAL = 0x0c,
    MS_INACCESSIBLE = 0x10,
};
enum { PERM_R = 1, PERM_W = 2, PERM_X = 4 };

typedef struct {
    uint64_t addr, size;
    uint32_t state, attr, perm;
} Region;

static Region regions[4096];
static int nregions;
static pthread_mutex_t mem_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t heap_size;

static void region_add(uint64_t addr, uint64_t size, uint32_t state, uint32_t perm) {
    if (nregions == (int)(sizeof regions / sizeof regions[0])) rt_fatal("switch1: too many memory regions");
    int i = nregions++;
    while (i > 0 && regions[i - 1].addr > addr) {
        regions[i] = regions[i - 1];
        i--;
    }
    regions[i] = (Region){addr, size, state, 0, perm};
}

static void region_remove(uint64_t addr) {
    for (int i = 0; i < nregions; i++)
        if (regions[i].addr == addr) {
            memmove(&regions[i], &regions[i + 1], (size_t)(nregions - i - 1) * sizeof(Region));
            nregions--;
            return;
        }
    rt_fatal("switch1: no memory region at %#llx", (unsigned long long)addr);
}

// The region containing addr, or the free (or inaccessible) gap around it.
static Region query(uint64_t addr) {
    if (addr >= ASPACE_END) return (Region){ASPACE_END, 0 - ASPACE_END, MS_INACCESSIBLE, 0, 0};
    uint64_t gap_start = 0;
    for (int i = 0; i < nregions; i++) {
        Region r = regions[i];
        if (addr < r.addr) return (Region){gap_start, r.addr - gap_start, MS_FREE, 0, 0};
        if (addr < r.addr + r.size) return r;
        gap_start = r.addr + r.size;
    }
    return (Region){gap_start, ASPACE_END - gap_start, MS_FREE, 0, 0};
}

static void *map_fixed(uint64_t addr, uint64_t size) {
    void *p = mmap((void *)addr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                   -1, 0);
    if (p == MAP_FAILED || (uint64_t)p != addr)
        rt_fatal("switch1: cannot map %#llx+%#llx: %s", (unsigned long long)addr, (unsigned long long)size,
                 strerror(errno));
    return p;
}

// Each thread's thread local region (0x200 bytes, TPIDRRO_EL0): the IPC message buffer at 0,
// the user TLS pointer at 0x1f8. One page holds eight.
static uint64_t tls_next = TLS_BASE;

static uint64_t new_tls(void) {
    pthread_mutex_lock(&mem_lock);
    if ((tls_next & 0xfff) == 0) {
        map_fixed(tls_next, 0x1000);
        region_add(tls_next, 0x1000, MS_THREAD_LOCAL, PERM_R | PERM_W);
    }
    uint64_t t = tls_next;
    tls_next += 0x200;
    pthread_mutex_unlock(&mem_lock);
    return t;
}

// ---- kernel objects and handles ---------------------------------------------------------
// One kernel lock serializes object state; waiters sleep on one condition variable that every
// state change broadcasts (simple and correct; see docs/dev/debt.md for the cost).

enum { K_THREAD = 1 };

typedef struct KObj {
    int type;
    int refs;
    // K_THREAD
    uint64_t tid;
    int32_t prio, core;
    uint64_t affinity;
    uint64_t tls;
    ThCtx init;
    int started, exited;
} KObj;

static pthread_mutex_t klock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t kcond = PTHREAD_COND_INITIALIZER;

#define MAX_HANDLES 1024
static KObj *handle_obj[MAX_HANDLES];
static uint32_t handle_serial[MAX_HANDLES];

enum {
    RC_INVALID_HANDLE = 0xe401,
    RC_OUT_OF_HANDLES = 0xd201,
    RC_INVALID_PRIORITY = 0xe001,
    RC_INVALID_CORE = 0xfa01,
};

static KObj main_thread;
static uint64_t next_tid = 0x50;

static KObj *self(void) {
    KObj *t = rt_thread_data();
    return t ? t : &main_thread;
}

// A handle is (serial << 15) | index, as Horizon builds them. Called with klock held.
static uint32_t handle_new(KObj *o) {
    for (uint32_t i = 1; i < MAX_HANDLES; i++)
        if (!handle_obj[i]) {
            handle_obj[i] = o;
            o->refs++;
            handle_serial[i] = (handle_serial[i] + 1) & 0x7fff;
            if (!handle_serial[i]) handle_serial[i] = 1;
            return handle_serial[i] << 15 | i;
        }
    return 0;
}

// Called with klock held; NULL for a bad handle.
static KObj *handle_get(uint32_t h) {
    if (h == H_CURRENT_THREAD) return self();
    uint32_t i = h & 0x7fff;
    if (i == 0 || i >= MAX_HANDLES || !handle_obj[i] || handle_serial[i] != h >> 15) return NULL;
    return handle_obj[i];
}

static KObj *thread_get(uint32_t h) {
    KObj *o = handle_get(h);
    return o && o->type == K_THREAD ? o : NULL;
}

// ---- process start -----------------------------------------------------------------------

void plat_start(ThCtx *c, uint64_t stack_top) {
    (void)stack_top; // the main thread's stack goes in the stack region instead
    if (theseus_platform_config_size != sizeof cfg) rt_fatal("switch1: no title settings in this build");
    memcpy(&cfg, theseus_platform_config, sizeof cfg);
    if (memcmp(cfg.magic, "TSW1", 4) != 0 || cfg.version != 1) rt_fatal("switch1: title settings of another version");

    uint64_t va, sz;
    uint32_t fl;
    for (int i = 0; rt_image_segment(i, &va, &sz, &fl); i++) {
        uint32_t perm = (fl & 4 ? PERM_R : 0) | (fl & 2 ? PERM_W : 0) | (fl & 1 ? PERM_X : 0);
        region_add(va, (sz + 0xfff) & ~0xfffull, fl & 2 ? MS_CODE_DATA : MS_CODE, perm);
    }
    uint64_t ssize = (cfg.main_stack_size + 0xfffull) & ~0xfffull;
    map_fixed(STACK_BASE, ssize);
    region_add(STACK_BASE, ssize, MS_STACK, PERM_R | PERM_W);

    main_thread.type = K_THREAD;
    main_thread.tid = next_tid++;
    main_thread.prio = cfg.main_priority;
    main_thread.core = cfg.main_core;
    main_thread.affinity = 1ull << cfg.main_core;
    main_thread.tls = new_tls();
    main_thread.started = 1;
    pthread_mutex_lock(&klock);
    uint32_t h = handle_new(&main_thread);
    pthread_mutex_unlock(&klock);

    // As the loader starts an application: x0 = 0 (no loader argument), x1 = the main thread.
    c->x[0] = 0;
    c->x[1] = h;
    c->sp = STACK_BASE + ssize;
    c->tpidrro = main_thread.tls;
}

// ---- supervisor calls --------------------------------------------------------------------

enum {
    RC_SUCCESS = 0,
    RC_INVALID_SIZE = 0xca01,
    RC_OUT_OF_MEMORY = 0xd001,
};

static uint64_t tick(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 19200000ull + (uint64_t)ts.tv_nsec * 192ull / 10000ull;
}

static _Noreturn void unimplemented(ThCtx *c, uint32_t imm, const char *what) {
    const char *name = imm < 0x80 && svc_names[imm] ? svc_names[imm] : "unknown";
    rt_fatal("switch1: svc %#x (%s)%s%s is not implemented (pc %#llx, x0 %#llx, x1 %#llx, x2 %#llx, x3 %#llx)",
             imm, name, what ? ": " : "", what ? what : "", (unsigned long long)c->pc,
             (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[2],
             (unsigned long long)c->x[3]);
}

static void svc_query_memory(ThCtx *c) {
    pthread_mutex_lock(&mem_lock);
    Region r = query(c->x[2]);
    pthread_mutex_unlock(&mem_lock);
    // MemoryInfo: addr, size, state, attribute, permission, ipc refcount, device refcount, pad.
    uint8_t *o = (uint8_t *)c->x[0];
    uint32_t zero = 0;
    memcpy(o, &r.addr, 8);
    memcpy(o + 8, &r.size, 8);
    memcpy(o + 16, &r.state, 4);
    memcpy(o + 20, &r.attr, 4);
    memcpy(o + 24, &r.perm, 4);
    memcpy(o + 28, &zero, 4);
    memcpy(o + 32, &zero, 4);
    memcpy(o + 36, &zero, 4);
    c->x[0] = RC_SUCCESS;
    c->x[1] = 0; // page info
}

static void svc_set_heap_size(ThCtx *c) {
    uint64_t size = c->x[1];
    if (size & 0x1fffff || size > HEAP_SIZE) {
        c->x[0] = RC_INVALID_SIZE;
        return;
    }
    pthread_mutex_lock(&mem_lock);
    if (size > heap_size) {
        map_fixed(HEAP_BASE + heap_size, size - heap_size);
    } else if (size < heap_size) {
        munmap((void *)(HEAP_BASE + size), heap_size - size);
    }
    if (heap_size) region_remove(HEAP_BASE);
    heap_size = size;
    if (size) region_add(HEAP_BASE, size, MS_NORMAL, PERM_R | PERM_W);
    pthread_mutex_unlock(&mem_lock);
    c->x[0] = RC_SUCCESS;
    c->x[1] = HEAP_BASE;
}

static void svc_get_info(ThCtx *c, uint32_t imm) {
    uint32_t type = (uint32_t)c->x[1];
    uint64_t sub = c->x[3], v;
    switch (type) {
    case 0: v = 0x7; break;                      // core mask: the application cores
    case 1: v = 0xfffffffffffffff0ull; break;    // priority mask: 4..63 (as the NPDM usually allows)
    case 2: v = ALIAS_BASE; break;
    case 3: v = ALIAS_SIZE; break;
    case 4: v = HEAP_BASE; break;
    case 5: v = HEAP_SIZE; break;
    case 6: v = TOTAL_MEMORY; break;
    case 7: v = heap_size; break;                // used memory (the heap is what the title allocates)
    case 8: v = 0; break;                        // debugger attached
    case 11: v = tick() * 0x9e3779b97f4a7c15ull ^ (sub + 1) * 0xbf58476d1ce4e5b9ull; break; // entropy
    case 12: v = CODE_BASE; break;
    case 13: v = ASPACE_END - CODE_BASE; break;
    case 14: v = STACK_BASE; break;
    case 15: v = STACK_SIZE; break;
    case 16: v = cfg.system_resource_size; break;
    case 17: v = 0; break;
    case 18: v = cfg.program_id; break;
    case 21: v = TOTAL_MEMORY; break;            // total non-system memory
    case 22: v = heap_size; break;
    case 23: v = 1; break;                       // is application
    default: {
        char why[64];
        snprintf(why, sizeof why, "info type %u, subtype %llu", type, (unsigned long long)sub);
        unimplemented(c, imm, why);
    }
    }
    c->x[0] = RC_SUCCESS;
    c->x[1] = v;
}

// ---- threads -------------------------------------------------------------------------------

static void svc_create_thread(ThCtx *c) {
    int32_t prio = (int32_t)c->x[4], core = (int32_t)c->x[5];
    if (prio < 0 || prio > 63) {
        c->x[0] = RC_INVALID_PRIORITY;
        return;
    }
    if (core == -2) core = cfg.main_core; // the process's ideal core
    if (core < 0 || core > 3) {
        c->x[0] = RC_INVALID_CORE;
        return;
    }
    KObj *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("switch1: out of memory creating a thread");
    t->type = K_THREAD;
    t->prio = prio;
    t->core = core;
    t->affinity = 1ull << core;
    t->tls = new_tls();
    t->init.pc = c->x[1];
    t->init.x[0] = c->x[2];
    t->init.sp = c->x[3];
    t->init.tpidrro = t->tls;
    t->init.fpcr = c->fpcr;
    pthread_mutex_lock(&klock);
    t->tid = next_tid++;
    uint32_t h = handle_new(t);
    pthread_mutex_unlock(&klock);
    if (!h) {
        free(t);
        c->x[0] = RC_OUT_OF_HANDLES;
        return;
    }
    c->x[0] = RC_SUCCESS;
    c->x[1] = h;
}

static void svc_start_thread(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    int ok = t && !t->started;
    if (ok) t->started = 1, t->refs++; // the running thread holds a reference
    pthread_mutex_unlock(&klock);
    if (!ok) {
        c->x[0] = RC_INVALID_HANDLE;
        return;
    }
    rt_thread_spawn(&t->init, t);
    c->x[0] = RC_SUCCESS;
}

static _Noreturn void svc_exit_thread(void) {
    KObj *t = self();
    pthread_mutex_lock(&klock);
    t->exited = 1;
    pthread_cond_broadcast(&kcond);
    pthread_mutex_unlock(&klock);
    if (t == &main_thread) _exit(0); // see docs/dev/debt.md
    rt_thread_exit();
}

static void svc_sleep_thread(ThCtx *c) {
    int64_t ns = (int64_t)c->x[0];
    if (ns <= 0) {
        sched_yield(); // 0, -1, -2: yield variants
    } else {
        struct timespec ts = {ns / 1000000000, ns % 1000000000};
        while (nanosleep(&ts, &ts) && errno == EINTR) {}
    }
}

// Thread properties: `which` 0 priority, 1 core mask, 2 id. Handle in x1 (x2 for the core mask).
static void svc_thread_query(ThCtx *c, int which) {
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)(which == 1 ? c->x[2] : c->x[1]));
    if (t) {
        if (which == 0) c->x[1] = (uint64_t)t->prio;
        if (which == 1) c->x[1] = (uint64_t)(uint32_t)t->core, c->x[2] = t->affinity;
        if (which == 2) c->x[1] = t->tid;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

static void svc_set_thread_priority(ThCtx *c) {
    int32_t prio = (int32_t)c->x[1];
    if (prio < 0 || prio > 63) {
        c->x[0] = RC_INVALID_PRIORITY;
        return;
    }
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (t) t->prio = prio;
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

static void svc_set_thread_core_mask(ThCtx *c) {
    int32_t core = (int32_t)c->x[1];
    uint64_t mask = c->x[2];
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (t) {
        if (core == -3) { // keep the ideal core
        } else if (core == -2) {
            t->core = cfg.main_core;
        } else {
            t->core = core;
        }
        if (mask) t->affinity = mask;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

static void svc_close_handle(ThCtx *c) {
    uint32_t h = (uint32_t)c->x[0];
    pthread_mutex_lock(&klock);
    KObj *o = h == H_CURRENT_THREAD || h == H_CURRENT_PROCESS ? NULL : handle_get(h);
    if (o) {
        handle_obj[h & 0x7fff] = NULL;
        if (--o->refs == 0 && o != &main_thread) free(o);
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = o || h == H_CURRENT_THREAD || h == H_CURRENT_PROCESS ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void plat_svc(ThCtx *c, uint32_t imm) {
    switch (imm) {
    case 0x01: svc_set_heap_size(c); return;
    case 0x06: svc_query_memory(c); return;
    case 0x07: _exit(0);
    case 0x08: svc_create_thread(c); return;
    case 0x09: svc_start_thread(c); return;
    case 0x0a: svc_exit_thread();
    case 0x0b: svc_sleep_thread(c); return;
    case 0x0c: svc_thread_query(c, 0); return;
    case 0x0d: svc_set_thread_priority(c); return;
    case 0x0e: svc_thread_query(c, 1); return;
    case 0x0f: svc_set_thread_core_mask(c); return;
    case 0x10: c->x[0] = (uint64_t)self()->core; return;
    case 0x16: svc_close_handle(c); return;
    case 0x1e: c->x[0] = tick(); return;
    case 0x24: c->x[0] = RC_SUCCESS, c->x[1] = 0x51; return; // GetProcessId: one process
    case 0x25: svc_thread_query(c, 2); return;
    case 0x26: // Break(reason, info, size)
        rt_fatal("switch1: the title called Break (reason %#llx, info %#llx+%#llx, pc %#llx)",
                 (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[2],
                 (unsigned long long)c->pc);
    case 0x27: // OutputDebugString(ptr, size)
        fprintf(stderr, "[guest] %.*s\n", (int)c->x[1], (const char *)c->x[0]);
        c->x[0] = RC_SUCCESS;
        return;
    case 0x29: svc_get_info(c, imm); return;
    }
    unimplemented(c, imm, NULL);
}

int plat_sysread(ThCtx *c, uint32_t reg, uint64_t *out) {
    (void)c, (void)reg, (void)out;
    return 0;
}

int plat_syswrite(ThCtx *c, uint32_t reg, uint64_t v) {
    (void)c, (void)reg, (void)v;
    return 0;
}
