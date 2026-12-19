// Source platform pack "switch1": the Horizon OS layer the title's code runs on (see horizon.h
// for the files). Supervisor calls not implemented yet are named and refused.
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

const char *const svc_names[0x80] = {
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

Config cfg;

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
    MS_SHARED = 0x06,
    MS_STACK = 0x0b,
    MS_THREAD_LOCAL = 0x0c,
    MS_INACCESSIBLE = 0x10,
};
enum { PERM_R = 1, PERM_W = 2, PERM_X = 4 };

typedef struct {
    uint64_t addr, size;
    uint32_t state, attr, perm;
} Region;

static Region *regions;
static int nregions, regions_cap;
static pthread_mutex_t mem_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t heap_size;

#define ATTR_LOCKED 1
#define ATTR_PHYS 0x80000000u

// Sets [addr, addr + size) to one region (MS_FREE: none), splitting what it overlaps.
static void region_set(uint64_t addr, uint64_t size, uint32_t state, uint32_t attr, uint32_t perm) {
    static Region *tmp;
    static int tmp_cap;
    // Every input region can split in two, plus the new one.
    int need = nregions * 2 + 2;
    if (need > tmp_cap) {
        tmp_cap = need * 2;
        tmp = realloc(tmp, (size_t)tmp_cap * sizeof(Region));
        if (!tmp) rt_fatal("switch1: out of memory");
    }
    int n = 0;
    uint64_t end = addr + size;
    for (int i = 0; i < nregions; i++) {
        Region r = regions[i];
        uint64_t rend = r.addr + r.size;
        if (rend <= addr || r.addr >= end) {
            tmp[n++] = r;
            continue;
        }
        if (r.addr < addr) tmp[n++] = (Region){r.addr, addr - r.addr, r.state, r.attr, r.perm};
        if (rend > end) tmp[n++] = (Region){end, rend - end, r.state, r.attr, r.perm};
    }
    if (state != MS_FREE) tmp[n++] = (Region){addr, size, state, attr, perm};
    for (int i = 1; i < n; i++)
        for (int k = i; k > 0 && tmp[k - 1].addr > tmp[k].addr; k--) {
            Region t = tmp[k];
            tmp[k] = tmp[k - 1];
            tmp[k - 1] = t;
        }
    // Neighbours with the same state, attributes and permissions are one region, as on the
    // console: a range that spans pieces split off earlier must query as a whole.
    int m = 0;
    for (int i = 0; i < n; i++) {
        Region *p = m ? &tmp[m - 1] : NULL;
        if (p && p->addr + p->size == tmp[i].addr && p->state == tmp[i].state && p->attr == tmp[i].attr &&
            p->perm == tmp[i].perm)
            p->size += tmp[i].size;
        else
            tmp[m++] = tmp[i];
    }
    if (m > regions_cap) {
        regions_cap = m * 2;
        regions = realloc(regions, (size_t)regions_cap * sizeof(Region));
        if (!regions) rt_fatal("switch1: out of memory");
    }
    memcpy(regions, tmp, (size_t)m * sizeof(Region));
    nregions = m;
}

static void region_add(uint64_t addr, uint64_t size, uint32_t state, uint32_t perm) {
    region_set(addr, size, state, 0, perm);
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

// Host pages that were unmapped or replaced, for the GPU's imports of guest memory: entry
// seq % CHANGES is the seq'th change. Written with mem_lock held.
#define CHANGES 64
static struct {
    uint64_t addr, size;
} changes[CHANGES];
static uint64_t changes_seq;

static void pages_changed(uint64_t addr, uint64_t size) {
    changes[changes_seq % CHANGES].addr = addr;
    changes[changes_seq % CHANGES].size = size;
    __atomic_store_n(&changes_seq, changes_seq + 1, __ATOMIC_RELEASE);
}

uint64_t gpu_host_seq(void) { return __atomic_load_n(&changes_seq, __ATOMIC_ACQUIRE); }

// The changes from *seq on, up to max of them, into out (address, size pairs); *seq moves past
// them. -1 if some were overwritten before they were read.
int gpu_host_changes(uint64_t *seq, uint64_t *out, int max) {
    pthread_mutex_lock(&mem_lock);
    int n = 0;
    if (changes_seq - *seq > CHANGES) {
        n = -1;
        *seq = changes_seq;
    }
    for (; n >= 0 && n < max && *seq < changes_seq; n++, ++*seq) {
        out[2 * n] = changes[*seq % CHANGES].addr;
        out[2 * n + 1] = changes[*seq % CHANGES].size;
    }
    pthread_mutex_unlock(&mem_lock);
    return n;
}

// The bounds of the ordinary, unlocked memory around addr; 0 if it is not such memory.
int gpu_host_region(uint64_t addr, uint64_t *lo, uint64_t *hi) {
    pthread_mutex_lock(&mem_lock);
    Region r = query(addr);
    int ok = r.state == MS_NORMAL && !(r.attr & ATTR_LOCKED);
    *lo = r.addr;
    *hi = r.addr + r.size;
    pthread_mutex_unlock(&mem_lock);
    return ok;
}

// Most vertex and constant buffers lie entirely in one live heap or physical
// region. Keep its mapping stable through the copy. Gaps may still have pages
// pinned by the GPU, so let the caller probe the host mapping in that case.
int gpu_copy_normal(void *dst, uint64_t addr, uint64_t size) {
    if (pthread_mutex_trylock(&mem_lock)) return 0;
    int lo = 0, hi = nregions;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (regions[mid].addr <= addr) lo = mid + 1;
        else hi = mid;
    }
    int copied = 0;
    if (lo) {
        Region r = regions[lo - 1];
        if (r.state == MS_NORMAL && !(r.attr & ATTR_LOCKED) && size <= r.size && addr - r.addr <= r.size - size) {
            memcpy(dst, (const void *)(uintptr_t)addr, size);
            copied = 1;
        }
    }
    pthread_mutex_unlock(&mem_lock);
    return copied;
}

// ---- host pages --------------------------------------------------------------------------
// Horizon maps in 4 KiB pages; a host page can be larger (16 KiB on the PS4 and Apple arm64) and
// then backs several guest pages. Per host page of the address space, host_pages holds how many
// guest pages it backs (HP_COUNT) and whether it is mapped (HP_MAPPED; mapped while it backs
// none: what an unmap left to the GPU, or the rest of an image segment's last page), or HP_SHARED
// for a page of a shared memory object mapped as itself. A host page is mapped while it backs a
// guest page; a guest page mapped into a host page already there is zeroed. THESEUS_HOST_PAGE (a
// larger power of two, up to 64 KiB) makes a host with smaller pages work in that size, to try
// this handling on it. Written with mem_lock held.
enum { HP_COUNT = 0x7f, HP_MAPPED = 0x80, HP_SHARED = 0xff };
static uint64_t host_page;
static uint8_t *host_pages;

static void host_pages_init(void) {
    host_page = pal_page_size();
    const char *e = getenv("THESEUS_HOST_PAGE");
    if (e) {
        uint64_t v = strtoull(e, NULL, 0);
        if (v < host_page || v > 0x10000 || (v & (v - 1))) rt_fatal("switch1: THESEUS_HOST_PAGE=%s is not a power of two from the host's page size to 64 KiB", e);
        host_page = v;
    }
    if (host_page < 0x1000 || host_page > 0x10000) rt_fatal("switch1: host pages of %#llx bytes", (unsigned long long)host_page);
    host_pages = pal_map(ASPACE_END / host_page);
    if (!host_pages) rt_fatal("switch1: out of memory");
}

static uint8_t *hp_entry(uint64_t addr) { return &host_pages[addr / host_page]; }

// How many guest pages of [a, end) lie in the host page at p.
static uint8_t hp_guest_pages(uint64_t p, uint64_t a, uint64_t end) {
    uint64_t lo = p > a ? p : a, hi = p + host_page < end ? p + host_page : end;
    return (uint8_t)((hi - lo) >> 12);
}

static void map_fixed(uint64_t addr, uint64_t size) {
    int e = pal_map_fixed(addr, size);
    if (e) rt_fatal("switch1: cannot map %#llx+%#llx: %s", (unsigned long long)addr, (unsigned long long)size, strerror(e));
}

// Notes guest pages [a, a + n) mapped by someone else (the image), so their host pages stay.
static void guest_mapped(uint64_t a, uint64_t n) {
    for (uint64_t p = a & ~(host_page - 1); p < a + n; p += host_page) *hp_entry(p) = HP_MAPPED | ((*hp_entry(p) & HP_COUNT) + hp_guest_pages(p, a, a + n));
}

// Maps the guest pages [a, a + n), free until now, read-write and zero-filled.
static void guest_map(uint64_t a, uint64_t n) {
    uint64_t end = a + n;
    for (uint64_t p = a & ~(host_page - 1); p < end;) {
        uint64_t q = p;
        while (q < end && !*hp_entry(q)) q += host_page; // unmapped host pages: one mapping
        if (q > p) {
            map_fixed(p, q - p);
            for (; p < q; p += host_page) *hp_entry(p) = HP_MAPPED | hp_guest_pages(p, a, end);
            continue;
        }
        uint8_t *s = hp_entry(p), k = hp_guest_pages(p, a, end);
        if (*s == HP_SHARED || (*s & HP_COUNT) + k > host_page >> 12)
            rt_fatal("switch1: guest memory at %#llx is mapped already", (unsigned long long)(p > a ? p : a));
        memset((void *)(uintptr_t)(p > a ? p : a), 0, (size_t)k << 12);
        *s += k;
        p += host_page;
    }
}

// Unmaps the guest pages [a, a + n); a host page goes with the last guest page it backs, unless
// keep (the GPU may still read it).
static void guest_unmap(uint64_t a, uint64_t n, int keep) {
    uint64_t end = a + n, run = 0, run_end = 0;
    for (uint64_t p = a & ~(host_page - 1); p < end; p += host_page) {
        uint8_t *s = hp_entry(p), k = hp_guest_pages(p, a, end);
        if (*s == HP_SHARED || (*s & HP_COUNT) < k)
            rt_fatal("switch1: guest memory at %#llx is not mapped", (unsigned long long)(p > a ? p : a));
        *s -= k;
        if (*s != HP_MAPPED || keep) continue;
        *s = 0;
        if (run_end != p) {
            if (run_end) pal_unmap(run, run_end - run);
            run = p;
        }
        run_end = p + host_page;
    }
    if (run_end) pal_unmap(run, run_end - run);
}

// Whether [a, a + n) is whole host pages backing no guest page; those an unmap left mapped are
// unmapped, so shared memory can be mapped there.
static int host_pages_free(uint64_t a, uint64_t n) {
    if ((a | n) & (host_page - 1)) return 0;
    for (uint64_t p = a; p < a + n; p += host_page)
        if (*hp_entry(p) & HP_COUNT) return 0; // HP_SHARED too
    for (uint64_t p = a; p < a + n; p += host_page)
        if (*hp_entry(p)) pal_unmap(p, host_page), *hp_entry(p) = 0;
    return 1;
}

// Each thread's thread local region (0x200 bytes, TPIDRRO_EL0): the IPC message buffer at 0,
// the user TLS pointer at 0x1f8. One page holds eight.
static uint64_t tls_next = TLS_BASE;

uint64_t new_tls(void) {
    pthread_mutex_lock(&mem_lock);
    if ((tls_next & 0xfff) == 0) {
        guest_map(tls_next, 0x1000);
        region_add(tls_next, 0x1000, MS_THREAD_LOCAL, PERM_R | PERM_W);
    }
    uint64_t t = tls_next;
    tls_next += 0x200;
    pthread_mutex_unlock(&mem_lock);
    return t;
}

// ---- process start -----------------------------------------------------------------------

#ifdef THESEUS_PAL_ORBIS
// The console starts the app with no environment: env.txt beside the image sets variables, one
// NAME=VALUE per line.
static void load_env_file(void) {
    char path[4096], line[4096];
    beside_image(path, sizeof path, "env.txt");
    FILE *f = fopen(path, "r");
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *eq = strchr(line, '=');
        if (!eq || eq == line) continue;
        *eq = 0;
        if (setenv(line, eq + 1, 1)) rt_fatal("switch1: env.txt: cannot set %s", line);
        rt_log("theseus: switch1: env.txt sets %s=%s\n", line, eq + 1);
    }
    fclose(f);
}
#endif

void plat_start(ThCtx *c, uint64_t stack_top) {
    (void)stack_top; // the main thread's stack goes in the stack region instead
#ifdef THESEUS_PAL_ORBIS
    load_env_file();
#endif
    if (theseus_platform_config_size != sizeof cfg) rt_fatal("switch1: no title settings in this build");
    memcpy(&cfg, theseus_platform_config, sizeof cfg);
    if (memcmp(cfg.magic, "TSW1", 4) != 0 || cfg.version != 3) rt_fatal("switch1: title settings of another version");

    host_pages_init();
    uint64_t va, sz;
    uint32_t fl;
    for (int i = 0; rt_image_segment(i, &va, &sz, &fl); i++) {
        uint32_t perm = (fl & 4 ? PERM_R : 0) | (fl & 2 ? PERM_W : 0) | (fl & 1 ? PERM_X : 0);
        region_add(va, (sz + 0xfff) & ~0xfffull, fl & 2 ? MS_CODE_DATA : MS_CODE, perm);
        guest_mapped(va, (sz + 0xfff) & ~0xfffull);
    }
    uint64_t ssize = (cfg.main_stack_size + 0xfffull) & ~0xfffull;
    guest_map(STACK_BASE, ssize);
    region_add(STACK_BASE, ssize, MS_STACK, PERM_R | PERM_W);

    nvn_start();
    uint32_t h;
    kernel_start(&h);
    // As the loader starts an application: x0 = 0 (no loader argument), x1 = the main thread.
    c->x[0] = 0;
    c->x[1] = h;
    c->sp = STACK_BASE + ssize;
    c->tpidrro = self()->tls;
}

// ---- supervisor calls --------------------------------------------------------------------

uint64_t tick(void) {
    uint64_t ns = pal_now_ns();
    return ns / 1000000000u * 19200000u + ns % 1000000000u * 192u / 10000u;
}

_Noreturn void unimplemented(ThCtx *c, uint32_t imm, const char *what) {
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
    uint32_t attr = r.attr & ~ATTR_PHYS;
    memcpy(o + 20, &attr, 4);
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
        guest_map(HEAP_BASE + heap_size, size - heap_size);
        write_watch_add(HEAP_BASE + heap_size, size - heap_size);
        pages_changed(HEAP_BASE + heap_size, size - heap_size);
    } else if (size < heap_size) {
        guest_unmap(HEAP_BASE + size, heap_size - size, 0);
        pages_changed(HEAP_BASE + size, heap_size - size);
    }
    region_set(HEAP_BASE, heap_size > size ? heap_size : size, MS_FREE, 0, 0);
    heap_size = size;
    if (size) region_add(HEAP_BASE, size, MS_NORMAL, PERM_R | PERM_W);
    pthread_mutex_unlock(&mem_lock);
    c->x[0] = RC_SUCCESS;
    c->x[1] = HEAP_BASE;
}

// MapMemory / UnmapMemory: the source's contents move to the destination in the stack region and
// back; meanwhile the source is locked. They are copied, as host pages can be larger than the
// guest's; the source stays accessible to the host.
static uint32_t check_map(uint64_t dst, uint64_t src, uint64_t size, int unmap) {
    if ((dst | src) & 0xfff) return RC_INVALID_ADDRESS;
    if (!size || size & 0xfff) return RC_INVALID_SIZE;
    if (dst < STACK_BASE || dst + size > STACK_BASE + STACK_SIZE || dst + size < dst) return RC_INVALID_MEMORY_REGION;
    Region d = query(dst), s = query(src);
    if (d.addr + d.size < dst + size || s.addr + s.size < src + size) return RC_INVALID_CURRENT_MEMORY;
    if (unmap ? d.state != MS_STACK || !(s.attr & ATTR_LOCKED) : d.state != MS_FREE || (s.attr & ~ATTR_PHYS) || !(s.perm & PERM_W))
        return RC_INVALID_CURRENT_MEMORY;
    return RC_SUCCESS;
}


static void svc_map_memory(ThCtx *c, int unmap) {
    uint64_t dst = c->x[0], src = c->x[1], size = c->x[2];
    pthread_mutex_lock(&mem_lock);
    uint32_t rc = check_map(dst, src, size, unmap);
    if (rc == RC_SUCCESS && !unmap) {
        Region s = query(src);
        guest_map(dst, size);
        memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, size);
        write_watch_add(dst, size);
        pages_changed(src, size);
        region_set(dst, size, MS_STACK, 0, PERM_R | PERM_W);
        region_set(src, size, s.state, ATTR_LOCKED | (s.attr & ATTR_PHYS), 0);
    } else if (rc == RC_SUCCESS) {
        Region s = query(src);
        memcpy((void *)(uintptr_t)src, (const void *)(uintptr_t)dst, size);
        write_watch_remove(dst, size);
        guest_unmap(dst, size, 0);
        pages_changed(dst, size);
        pages_changed(src, size);
        region_set(dst, size, MS_FREE, 0, 0);
        region_set(src, size, s.state, s.attr & ATTR_PHYS, PERM_R | PERM_W);
    }
    pthread_mutex_unlock(&mem_lock);
    c->x[0] = rc;
}

// MapPhysicalMemory / UnmapPhysicalMemory: the free pages of a range in the alias region get
// fresh zeroed memory (the title's system resource pool) and are returned on unmap. Pages
// mapped this way carry ATTR_PHYS so an unmap leaves the title's other mappings alone.
static void svc_map_physical_memory(ThCtx *c, int unmap) {
    uint64_t addr = c->x[0], size = c->x[1];
    if (addr & 0xfff) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    if (!size || size & 0xfff) {
        c->x[0] = RC_INVALID_SIZE;
        return;
    }
    if (addr < ALIAS_BASE || addr + size > ALIAS_BASE + ALIAS_SIZE || addr + size < addr) {
        c->x[0] = RC_INVALID_MEMORY_REGION;
        return;
    }
    // The pages the GPU still maps stay readable for it: nvmap pins them, so on the console they
    // outlive the unmap. They go when the range is mapped again.
    int keep = unmap && gpu_maps_host(addr, size);
    if (getenv("THESEUS_TRACE_SVC") && unmap) rt_log("[svc]   unmap %#llx keep %d\n", (unsigned long long)addr, keep);
    pthread_mutex_lock(&mem_lock);
    uint64_t end = addr + size;
    for (uint64_t a = addr; a < end;) {
        Region r = query(a);
        uint64_t n = r.addr + r.size < end ? r.addr + r.size - a : end - a;
        if (!unmap && r.state == MS_FREE) {
            pages_changed(a, n); // what an earlier unmap left to the GPU is zeroed
            guest_map(a, n);
            write_watch_add(a, n);
            region_set(a, n, MS_NORMAL, ATTR_PHYS, PERM_R | PERM_W);
        } else if (unmap && r.state != MS_FREE && (r.attr & ATTR_PHYS)) {
            guest_unmap(a, n, keep);
            if (!keep) pages_changed(a, n);
            region_set(a, n, MS_FREE, 0, 0);
        }
        a += n;
    }
    pthread_mutex_unlock(&mem_lock);
    c->x[0] = RC_SUCCESS;
}

// SetMemoryPermission(addr, size, perm): the permission is recorded for QueryMemory; the host
// keeps the pages readable and writable (the lifted code never executes from them).
static void svc_set_memory_permission(ThCtx *c) {
    uint64_t addr = c->x[0], size = c->x[1];
    uint32_t perm = (uint32_t)c->x[2];
    if (addr & 0xfff) c->x[0] = RC_INVALID_ADDRESS;
    else if (!size || size & 0xfff || addr + size < addr) c->x[0] = RC_INVALID_SIZE;
    else if (perm != 0 && perm != PERM_R && perm != (PERM_R | PERM_W)) c->x[0] = RC_INVALID_NEW_MEMORY_PERMISSION;
    else {
        pthread_mutex_lock(&mem_lock);
        uint32_t rc = RC_SUCCESS;
        for (uint64_t at = addr; at < addr + size;) {
            Region r = query(at);
            if (r.state != MS_NORMAL && r.state != MS_CODE && r.state != MS_CODE_DATA) rc = RC_INVALID_CURRENT_MEMORY;
            at = r.addr + r.size;
        }
        for (uint64_t at = addr; rc == RC_SUCCESS && at < addr + size;) {
            Region r = query(at);
            uint64_t end = r.addr + r.size < addr + size ? r.addr + r.size : addr + size;
            region_set(at, end - at, r.state, r.attr, perm);
            at = end;
        }
        pthread_mutex_unlock(&mem_lock);
        c->x[0] = rc;
    }
}

// SetMemoryAttribute(addr, size, mask, attribute): only "uncached" (8), which the host's
// coherent memory ignores; it is recorded for QueryMemory.
#define ATTR_UNCACHED 8
#define ATTR_PERMISSION_LOCKED 0x10 // SDK 19+: the permission can no longer change
static void svc_set_memory_attribute(ThCtx *c) {
    uint64_t addr = c->x[0], size = c->x[1];
    uint32_t mask = (uint32_t)c->x[2], attr = (uint32_t)c->x[3];
    if (addr & 0xfff) c->x[0] = RC_INVALID_ADDRESS;
    else if (!size || size & 0xfff || addr + size < addr) c->x[0] = RC_INVALID_SIZE;
    else if ((mask | attr) != mask || (mask | attr) & ~(ATTR_UNCACHED | ATTR_PERMISSION_LOCKED)) c->x[0] = RC_INVALID_COMBINATION;
    else {
        pthread_mutex_lock(&mem_lock);
        uint32_t rc = RC_SUCCESS;
        for (uint64_t at = addr; at < addr + size;) {
            Region r = query(at);
            if (r.state != MS_NORMAL && r.state != MS_CODE_DATA && r.state != MS_STACK) rc = RC_INVALID_CURRENT_MEMORY;
            at = r.addr + r.size;
        }
        for (uint64_t at = addr; rc == RC_SUCCESS && at < addr + size;) {
            Region r = query(at);
            uint64_t end = r.addr + r.size < addr + size ? r.addr + r.size : addr + size;
            region_set(at, end - at, r.state, (r.attr & ~mask) | attr, r.perm);
            at = end;
        }
        pthread_mutex_unlock(&mem_lock);
        c->x[0] = rc;
    }
}

// ---- shared memory ---------------------------------------------------------------------------
// Backed by a host shared memory object: services write through their own view (shmem_store),
// the title maps the same pages where it chooses, or a copy where they cannot be shared.

KObj *shmem_new(uint64_t size, void **view) {
    KObj *o = calloc(1, sizeof *o);
    if (!o) rt_fatal("switch1: out of memory");
    o->type = K_SHARED_MEMORY;
    o->refs = 1;
    o->size = size;
    uint64_t host_size = (size + host_page - 1) & ~(host_page - 1), at = 0;
    o->shm = pal_shm_new(host_size);
    if (o->shm < 0) rt_fatal("switch1: cannot create shared memory: %s", strerror(pal_errno()));
    int e = pal_map_shared(o->shm, host_size, &at);
    if (e) rt_fatal("switch1: cannot map shared memory: %s", strerror(e));
    o->view = (void *)(uintptr_t)at;
    *view = o->view;
    return o;
}

static void store(uint8_t *at, const void *src, size_t len) {
    if (len == 8 && !((uintptr_t)at & 7)) {
        uint64_t v;
        memcpy(&v, src, 8);
        __atomic_store_n((uint64_t *)at, v, __ATOMIC_RELEASE);
    } else if (len == 4 && !((uintptr_t)at & 3)) {
        uint32_t v;
        memcpy(&v, src, 4);
        __atomic_store_n((uint32_t *)at, v, __ATOMIC_RELEASE);
    } else {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        memcpy(at, src, len);
    }
}

// mem_lock keeps a store and the copy made when the title maps the object in one order.
void shmem_store(KObj *o, uint64_t off, const void *src, size_t len) {
    if (off > o->size || len > o->size - off) rt_fatal("switch1: shared memory store at %#llx+%#llx", (unsigned long long)off, (unsigned long long)len);
    pthread_mutex_lock(&mem_lock);
    store((uint8_t *)o->view + off, src, len);
    if (o->mirror) store((uint8_t *)(uintptr_t)o->mirror + off, src, len);
    pthread_mutex_unlock(&mem_lock);
}

static void svc_map_shared_memory(ThCtx *c, int unmap) {
    uint64_t addr = c->x[1], size = c->x[2];
    pthread_mutex_lock(&klock);
    KObj *o = handle_get((uint32_t)c->x[0]);
    if (o && o->type != K_SHARED_MEMORY) o = NULL;
    pthread_mutex_unlock(&klock);
    uint32_t rc = RC_SUCCESS;
    if (!o) rc = RC_INVALID_HANDLE;
    else if (addr & 0xfff) rc = RC_INVALID_ADDRESS;
    else if (!size || size & 0xfff || size != ((o->size + 0xfff) & ~0xfffull)) rc = RC_INVALID_SIZE;
    if (rc != RC_SUCCESS) {
        c->x[0] = rc;
        return;
    }
    pthread_mutex_lock(&mem_lock);
    Region r = query(addr);
    if (r.addr + r.size < addr + size || r.state != (unmap ? MS_SHARED : MS_FREE)) {
        rc = RC_INVALID_CURRENT_MEMORY;
    } else if (unmap) {
        if (o->mirror == addr) {
            o->mirror = 0;
            guest_unmap(addr, size, 0);
        } else {
            pal_unmap(addr, size);
            for (uint64_t p = addr; p < addr + size; p += host_page) *hp_entry(p) = 0;
        }
        pages_changed(addr, size);
        region_set(addr, size, MS_FREE, 0, 0);
    } else {
        if (host_pages_free(addr, size)) {
            uint64_t at = addr;
            int e = pal_map_shared(o->shm, size, &at);
            if (e) rt_fatal("switch1: cannot map shared memory at %#llx: %s", (unsigned long long)addr, strerror(e));
            for (uint64_t p = addr; p < addr + size; p += host_page) *hp_entry(p) = HP_SHARED;
        } else if (o->mirror) {
            rt_fatal("switch1: shared memory mapped a second time where the host cannot share its pages (%#llx)", (unsigned long long)addr);
        } else {
            guest_map(addr, size);
            memcpy((void *)(uintptr_t)addr, o->view, size);
            o->mirror = addr;
        }
        region_set(addr, size, MS_SHARED, 0, (uint32_t)c->x[3] & (PERM_R | PERM_W));
    }
    pthread_mutex_unlock(&mem_lock);
    c->x[0] = rc;
}

static uint64_t user_exception_page(void) {
    static uint64_t page;
    if (!page) page = (uint64_t)(uintptr_t)aligned_alloc(0x1000, 0x1000), memset((void *)(uintptr_t)page, 0, 0x1000);
    return page;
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
    case 20: v = user_exception_page(); break;   // process-local region (user exception context)
    case 21: v = TOTAL_MEMORY; break;            // total non-system memory
    case 22: v = heap_size; break;
    case 23: v = 1; break;                       // is application
    case 28: v = 0; break;                       // alias region extra size
    default: {
        char why[64];
        snprintf(why, sizeof why, "info type %u, subtype %llu", type, (unsigned long long)sub);
        unimplemented(c, imm, why);
    }
    }
    c->x[0] = RC_SUCCESS;
    c->x[1] = v;
}

// The guest's return addresses at a Break, by its frame pointer chain (frames live in the stack
// region), for finding which code gave up.
static void break_frames(const ThCtx *c) {
    rt_log("theseus: switch1: Break from %#llx, called from:\n", (unsigned long long)c->x[30]);
    uint64_t fp = c->x[29];
    for (int i = 0; i < 32 && fp >= STACK_BASE && fp + 16 <= STACK_BASE + STACK_SIZE && !(fp & 7); i++) {
        const uint64_t *f = (const uint64_t *)fp;
        if (!f[1]) break;
        rt_log("  %#llx\n", (unsigned long long)f[1]);
        if (f[0] <= fp) break; // frames go up the stack
        fp = f[0];
    }
}

static void svc_dispatch(ThCtx *c, uint32_t imm) {
    switch (imm) {
    case 0x01: svc_set_heap_size(c); return;
    case 0x02: svc_set_memory_permission(c); return;
    case 0x03: svc_set_memory_attribute(c); return;
    case 0x04: svc_map_memory(c, 0); return;
    case 0x05: svc_map_memory(c, 1); return;
    case 0x06: svc_query_memory(c); return;
    case 0x07: pal_exit(0);
    case 0x08: svc_create_thread(c); return;
    case 0x09: svc_start_thread(c); return;
    case 0x0a: svc_exit_thread();
    case 0x0b: svc_sleep_thread(c); return;
    case 0x0c: svc_thread_query(c, 0); return;
    case 0x0d: svc_set_thread_priority(c); return;
    case 0x0e: svc_thread_query(c, 1); return;
    case 0x0f: svc_set_thread_core_mask(c); return;
    case 0x10: c->x[0] = (uint64_t)self()->core; return;
    case 0x11: svc_signal_event(c); return;
    case 0x12: svc_clear_event(c); return;
    case 0x13: svc_map_shared_memory(c, 0); return;
    case 0x14: svc_map_shared_memory(c, 1); return;
    case 0x15: svc_create_transfer_memory(c); return;
    case 0x16: svc_close_handle(c); return;
    case 0x17: svc_reset_signal(c); return;
    case 0x18: svc_wait_synchronization(c); return;
    case 0x19: svc_cancel_synchronization(c); return;
    case 0x1a: svc_arbitrate_lock(c); return;
    case 0x1b: svc_arbitrate_unlock(c); return;
    case 0x1c: svc_wait_process_wide_key(c); return;
    case 0x1d: svc_signal_process_wide_key(c); return;
    case 0x1e: c->x[0] = tick(); return;
    case 0x1f: svc_connect_to_named_port(c); return;
    case 0x21: svc_send_sync_request(c, c->tpidrro, (uint32_t)c->x[0]); return;
    case 0x22: svc_send_sync_request(c, c->x[0], (uint32_t)c->x[2]); return;
    case 0x24: c->x[0] = RC_SUCCESS, c->x[1] = 0x51; return; // GetProcessId: one process
    case 0x25: svc_thread_query(c, 2); return;
    case 0x26: // Break(reason, info, size): a 4-byte info is the result that ended the title
        break_frames(c);
        if (c->x[2] == 4 && c->x[1])
            rt_fatal("switch1: the title called Break (reason %#llx, result %#x, pc %#llx)", (unsigned long long)c->x[0],
                     *(const uint32_t *)c->x[1], (unsigned long long)c->pc);
        rt_fatal("switch1: the title called Break (reason %#llx, info %#llx+%#llx, pc %#llx)",
                 (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[2],
                 (unsigned long long)c->pc);
    case 0x27: // OutputDebugString(ptr, size)
        rt_log("[guest] %.*s\n", (int)c->x[1], (const char *)c->x[0]);
        c->x[0] = RC_SUCCESS;
        return;
    case 0x29: svc_get_info(c, imm); return;
    case 0x2c: svc_map_physical_memory(c, 0); return;
    case 0x2d: svc_map_physical_memory(c, 1); return;
    case 0x32: svc_set_thread_activity(c); return;
    case 0x33: svc_get_thread_context(c); return;
    case 0x34: svc_wait_for_address(c); return;
    case 0x35: svc_signal_to_address(c); return;
    case 0x45: svc_create_event(c); return;
    }
    unimplemented(c, imm, NULL);
}

// THESEUS_TRACE_SVC prints every svc but the blocking and per-frame ones: number, arguments, result.
void plat_svc(ThCtx *c, uint32_t imm) {
    static int trace = -1;
    if (trace < 0) trace = getenv("THESEUS_TRACE_SVC") != NULL;
    kernel_svc_enter(c);
    int prof = perf_active() && perf_main_thread();
    uint64_t pt0 = prof ? pal_now_ns() : 0, pb0 = prof ? self()->perf_blocked_ns : 0;
    if (trace && imm != 0x21 && imm != 0x18 && imm != 0x1a && imm != 0x1b && imm != 0x1c && imm != 0x1d && imm != 0x0b && imm != 0x1e) {
        uint64_t a0 = c->x[0], a1 = c->x[1], a2 = c->x[2], a3 = c->x[3];
        svc_dispatch(c, imm);
        rt_log("[svc] t%llu %#x(%#llx, %#llx, %#llx, %#llx) -> %#llx, %#llx\n", (unsigned long long)self()->tid, imm, (unsigned long long)a0,
                (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3, (unsigned long long)c->x[0],
                (unsigned long long)c->x[1]);
    } else if (trace && imm == 0x18 && (int64_t)c->x[3] < 0 && c->x[2] > 0 && c->x[2] <= 0x40) {
        // An unbounded wait is where a stalled title is usually stuck: show what it waits on.
        KObj *o = handle_get(*(const uint32_t *)c->x[1]);
        rt_log("[svc] wait on %#x (%s) (+%d more), no timeout\n", *(const uint32_t *)c->x[1],
                o && o->label ? o->label : "?", (int)c->x[2] - 1);
        svc_dispatch(c, imm);
        rt_log("[svc] wait done\n");
    } else {
        svc_dispatch(c, imm);
    }
    if (prof) perf_note_svc(imm, pal_now_ns() - pt0, self()->perf_blocked_ns - pb0);
    kernel_svc_leave();
}

int plat_sysread(ThCtx *c, uint32_t reg, uint64_t *out) {
    (void)c, (void)reg, (void)out;
    return 0;
}

int plat_syswrite(ThCtx *c, uint32_t reg, uint64_t v) {
    (void)c, (void)reg, (void)v;
    return 0;
}

int console_docked(void) {
    static int docked = -1;
    if (docked < 0) {
        const char *v = getenv("THESEUS_DOCKED");
        docked = v != NULL && v[0] != '\0' && v[0] != '0';
    }
    return docked;
}
