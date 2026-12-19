// "nvdrv": the GPU driver's interface. Devices are opened by path and driven by ioctls whose
// number encodes the argument size and direction, as on Linux:
//   bits 0-7 command, 8-15 group, 16-29 argument size, 30 written by the caller, 31 read back.
// An ioctl works on its argument (the input buffer, copied in) and copies it back out.
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    NV_SUCCESS = 0,
    NV_NOT_IMPLEMENTED = 1,
    NV_NOT_INITIALIZED = 3,
    NV_BAD_PARAMETER = 4,
    NV_TIMEOUT = 5,
    NV_INSUFFICIENT_MEMORY = 6,
    NV_INVALID_STATE = 8,
    NV_BAD_VALUE = 0xb,
    NV_FILE_OPERATION_FAILED = 0x30003,
};

enum { DEV_NVMAP = 1, DEV_CTRL, DEV_CTRL_GPU, DEV_AS_GPU, DEV_GPU, DEV_NVDEC, DEV_VIC };

static const struct {
    const char *path;
    int dev;
} dev_paths[] = {
    {"/dev/nvmap", DEV_NVMAP},
    {"/dev/nvhost-ctrl", DEV_CTRL},
    {"/dev/nvhost-ctrl-gpu", DEV_CTRL_GPU},
    {"/dev/nvhost-as-gpu", DEV_AS_GPU},
    {"/dev/nvhost-gpu", DEV_GPU},
    {"/dev/nvhost-nvdec", DEV_NVDEC},
    {"/dev/nvhost-vic", DEV_VIC},
};

static const char *dev_name(int dev) {
    for (size_t i = 0; i < sizeof dev_paths / sizeof dev_paths[0]; i++)
        if (dev_paths[i].dev == dev) return dev_paths[i].path;
    return "?";
}

void video_run(int chan, int vic, const uint32_t *w, uint32_t n); // video.c

static pthread_mutex_t nv_lock = PTHREAD_MUTEX_INITIALIZER;

#define PERF_NV 64
typedef struct {
    int dev;
    uint32_t group, nr;
    uint64_t calls, ns;
} PerfNv;
static PerfNv perf_nv[PERF_NV];
static uint64_t perf_nv_lock_ns, perf_gq_calls, perf_gq_ns;

void perf_nv_note(int dev, uint32_t group, uint32_t nr, uint64_t ns) {
    for (int i = 0; i < PERF_NV; i++) {
        if (!perf_nv[i].calls) {
            perf_nv[i] = (PerfNv){dev, group, nr, 1, ns};
            return;
        }
        if (perf_nv[i].dev == dev && perf_nv[i].group == group && perf_nv[i].nr == nr) {
            perf_nv[i].calls++;
            perf_nv[i].ns += ns;
            return;
        }
    }
}

void perf_nv_lock_note(uint64_t ns) { perf_nv_lock_ns += ns; }

void perf_gpu_queue_note(uint64_t ns) {
    perf_gq_calls++;
    perf_gq_ns += ns;
}

void perf_nv_dump(void) {
    PerfNv top[12] = {{0}};
    for (int i = 0; i < PERF_NV; i++) {
        if (!perf_nv[i].calls) continue;
        for (int k = 0; k < 12; k++)
            if (perf_nv[i].ns > top[k].ns) {
                for (int j = 11; j > k; j--) top[j] = top[j - 1];
                top[k] = perf_nv[i];
                break;
            }
        perf_nv[i] = (PerfNv){0};
    }
    for (int k = 0; k < 12 && top[k].calls; k++)
        rt_log("[nv] dev=%d %c/%02x calls=%llu time=%.1fms\n", top[k].dev, (int)top[k].group, top[k].nr,
               (unsigned long long)top[k].calls, top[k].ns / 1e6);
    if (perf_nv_lock_ns) rt_log("[nvlock] time=%.1fms\n", perf_nv_lock_ns / 1e6);
    if (perf_gq_calls)
        rt_log("[gq] calls=%llu time=%.1fms\n", (unsigned long long)perf_gq_calls, perf_gq_ns / 1e6);
    perf_nv_lock_ns = perf_gq_calls = perf_gq_ns = 0;
}

#define MAX_FDS 256
static int fds[MAX_FDS]; // device per fd; 0: closed

// ---- nvmap: memory handles -------------------------------------------------------------------

typedef struct {
    uint32_t size, orig_size, align, flags;
    uint8_t kind, allocated;
    uint64_t addr; // the CPU (guest) address backing it
    uint32_t iova; // its address for the video engines once pinned (0: never pinned)
    int refs;
} NvMap;

#define MAX_NVMAP 4096
static NvMap nvmaps[MAX_NVMAP]; // id = index * 4 + 1 (0 is never valid)

static NvMap *nvmap_get(uint32_t id) {
    if (!id || (id - 1) % 4 || (id - 1) / 4 >= MAX_NVMAP) return NULL;
    NvMap *m = &nvmaps[(id - 1) / 4];
    return m->refs ? m : NULL;
}

uint64_t nvmap_address(uint32_t id, uint64_t *size) {
    pthread_mutex_lock(&nv_lock);
    NvMap *m = nvmap_get(id);
    uint64_t a = m && m->allocated ? m->addr : 0;
    if (size) *size = m ? m->size : 0;
    pthread_mutex_unlock(&nv_lock);
    return a;
}

// The host address of video engine memory: len bytes at the address iova (a pinned handle's
// address and an offset in it), or NULL. The caller holds nv_lock.
uint8_t *nvdrv_iova(uint64_t iova, uint64_t len) {
    for (int i = 0; i < MAX_NVMAP; i++) {
        NvMap *m = &nvmaps[i];
        if (m->refs && m->iova && m->allocated && iova >= m->iova && iova + len <= (uint64_t)m->iova + m->size)
            return (uint8_t *)(m->addr + (iova - m->iova));
    }
    return NULL;
}

static uint32_t nvmap_ioctl(uint32_t nr, uint8_t *a) {
    uint32_t w[8];
    memcpy(w, a, sizeof w < 32 ? sizeof w : 32);
    switch (nr) {
    case 0x01: { // Create {size; out handle}
        for (int i = 0; i < MAX_NVMAP; i++)
            if (!nvmaps[i].refs) {
                nvmaps[i] = (NvMap){.size = (w[0] + 0xfff) & ~0xfffu, .orig_size = w[0], .refs = 1};
                uint32_t id = (uint32_t)i * 4 + 1;
                memcpy(a + 4, &id, 4);
                return NV_SUCCESS;
            }
        return NV_INSUFFICIENT_MEMORY;
    }
    case 0x03: { // FromId {id; out handle}: handles and ids are the same
        NvMap *m = nvmap_get(w[0]);
        if (!m) return NV_BAD_VALUE;
        m->refs++;
        memcpy(a + 4, &w[0], 4);
        return NV_SUCCESS;
    }
    case 0x04: { // Alloc {handle, heap_mask, flags, align, kind, pad[7], address}
        NvMap *m = nvmap_get(w[0]);
        uint32_t align = w[3];
        if (!m || (align & (align - 1))) return NV_BAD_VALUE;
        if (m->allocated) return NV_INSUFFICIENT_MEMORY;
        m->flags = w[2];
        m->align = align < 0x1000 ? 0x1000 : align;
        m->kind = a[16];
        memcpy(&m->addr, a + 24, 8);
        m->allocated = 1;
        return NV_SUCCESS;
    }
    case 0x05: { // Free {handle, pad; out address, size, flags}
        NvMap *m = nvmap_get(w[0]);
        if (!m) return NV_SUCCESS;
        memcpy(a + 8, &m->addr, 8);
        memcpy(a + 16, &m->size, 4);
        memset(a + 20, 0, 4);
        if (--m->refs == 0) memset(m, 0, sizeof *m);
        return NV_SUCCESS;
    }
    case 0x09: { // Param {handle, param; out result}
        NvMap *m = nvmap_get(w[0]);
        if (!m) return NV_BAD_VALUE;
        uint32_t v;
        switch (w[1]) {
        case 1: v = m->orig_size; break;
        case 2: v = m->align; break;
        case 3: v = (uint32_t)-22; break; // base: EINVAL
        case 4: v = m->allocated ? 0x40000000 : 0; break;
        case 5: v = m->kind; break;
        case 6: v = 0; break; // not mapped as shared memory
        default: return NV_BAD_VALUE;
        }
        memcpy(a + 8, &v, 4);
        return NV_SUCCESS;
    }
    case 0x0e: { // GetId {out id; handle}
        if (!nvmap_get(w[1])) return NV_BAD_VALUE;
        memcpy(a, &w[1], 4);
        return NV_SUCCESS;
    }
    }
    return 0xffffffff;
}

// ---- nvhost-ctrl-gpu: what the GPU is ---------------------------------------------------------

// GPU characteristics of the console's GM20B.
static void gpu_characteristics(uint8_t *gc) {
    uint32_t w[40] = {0};
    uint64_t v;
    w[0] = 0x120;  // arch: GM200
    w[1] = 0xb;    // implementation: GM20B
    w[2] = 0xa1;   // revision
    w[3] = 1;      // GPCs
    v = 0x40000;   // L2 cache size
    memcpy(&w[4], &v, 8);
    w[8] = 2;      // TPCs per GPC
    w[9] = 0x20;   // bus: AXI
    w[10] = 0x20000; // big page size
    w[11] = 0x20000; // compression page size
    w[12] = 0x1b;  // PDE coverage bits
    w[13] = 0x30000; // available big page sizes
    w[14] = 1;     // GPC mask
    w[15] = 0x503; // SM version
    w[16] = 0x503; // SPA version
    w[17] = 0x80;  // warps
    w[18] = 0x28;  // VA bits
    v = 0x55;      // flags
    memcpy(&w[20], &v, 8);
    w[22] = 0x902d; // 2D class
    w[23] = 0xb197; // 3D class
    w[24] = 0xb1c0; // compute class
    w[25] = 0xb06f; // GPFIFO class
    w[26] = 0xa140; // inline-to-memory class
    w[27] = 0xb0b5; // DMA copy class
    w[28] = 1;      // FBPs
    w[30] = 2;      // LTCs per FBP
    w[31] = 1;      // LTSs per LTC
    w[33] = 1;      // max GPCs
    w[34] = 0x21d70; // ROP L2 enable mask
    v = 0x6230326d67; // "gm20b"
    memcpy(&w[36], &v, 8);
    memcpy(gc, w, 0xa0);
}

#define MAX_ZBC 16
static struct {
    uint32_t color_ds[4], color_l2[4], depth, format, type, refs;
} zbc[MAX_ZBC];
static int nzbc;

static uint32_t ctrl_gpu_ioctl(uint32_t group, uint32_t nr, uint8_t *a, Buf out2) {
    if (group != 'G') return 0xffffffff;
    uint32_t w[16];
    memcpy(w, a, sizeof w);
    switch (nr) {
    case 0x01: // ZCullGetCtxSize
        w[0] = 1;
        memcpy(a, w, 4);
        return NV_SUCCESS;
    case 0x02: { // ZCullGetInfo
        static const uint32_t info[10] = {0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10};
        memcpy(a, info, sizeof info);
        return NV_SUCCESS;
    }
    case 0x03: { // ZbcSetTable {color ds[4], color l2[4], depth, format, type}
        if (w[10] > 2) return NV_BAD_PARAMETER;
        for (int i = 0; i < nzbc; i++)
            if (zbc[i].type == w[10] && zbc[i].format == w[9] && !memcmp(zbc[i].color_ds, w, 32) && zbc[i].depth == w[8]) {
                zbc[i].refs++;
                return NV_SUCCESS;
            }
        if (nzbc == MAX_ZBC) return NV_INSUFFICIENT_MEMORY;
        memcpy(zbc[nzbc].color_ds, w, 16);
        memcpy(zbc[nzbc].color_l2, w + 4, 16);
        zbc[nzbc].depth = w[8];
        zbc[nzbc].format = w[9];
        zbc[nzbc].type = w[10];
        zbc[nzbc++].refs = 1;
        return NV_SUCCESS;
    }
    case 0x05: // GetCharacteristics {buffer size, buffer address, characteristics}
        gpu_characteristics(a + 16);
        w[0] = 0xa0, w[1] = 0;
        memcpy(a, w, 8);
        if (out2.size >= 0xa0) memcpy((void *)out2.addr, a + 16, 0xa0);
        return NV_SUCCESS;
    case 0x06: // GetTpcMasks {mask buffer size, pad, address, out mask}: both TPCs
        if (w[0]) w[4] = 3;
        memcpy(a, w, 24);
        if (out2.size >= 4) memcpy((void *)out2.addr, &w[4], 4);
        return NV_SUCCESS;
    case 0x07: // FlushL2: the GPU's caches are not modelled
        return NV_SUCCESS;
    case 0x13: // VsmsMapping: not modelled (the Switch's own driver answers the same)
        return NV_NOT_IMPLEMENTED;
    case 0x14: // GetActiveSlotMask
        w[0] = 7, w[1] = 1;
        memcpy(a, w, 8);
        return NV_SUCCESS;
    case 0x15: // PmuGetGpuLoad
        w[0] = 100;
        memcpy(a, w, 4);
        return NV_SUCCESS;
    case 0x1c: { // GetGpuTime: nanoseconds
        uint64_t ns = pal_now_ns();
        memcpy(a, &ns, 8);
        return NV_SUCCESS;
    }
    }
    return 0xffffffff;
}

// ---- syncpoints ------------------------------------------------------------------------------
// A fence {syncpoint, value} is reached once the syncpoint's counter reaches the value. A
// submission's increments are handed out at once (`syncpt_max`, what its fence names) and reached
// when its work is done: a GPU submission's once the GPU thread has run it and the host GPU has
// finished the work it waits for (rt/src/gpu.rs calls `nvdrv_syncpt_reach`). Video engine
// submissions run at once and reach their increments when they return. An asynchronous wait that
// times out leaves an event slot armed (`armed`), signalled when its fence is reached.

#define MAX_SYNCPOINTS 192
static uint32_t syncpt[MAX_SYNCPOINTS];     // reached; read and written atomically
static uint32_t syncpt_max[MAX_SYNCPOINTS]; // handed out; with nv_lock held
static uint8_t syncpt_used[MAX_SYNCPOINTS];
static pthread_mutex_t syncpt_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t syncpt_moved = PTHREAD_COND_INITIALIZER; // pal_cond_init'd at the first wait
static int syncpt_moved_init;

static uint32_t syncpt_alloc(void) {
    for (uint32_t i = 1; i < MAX_SYNCPOINTS; i++)
        if (!syncpt_used[i]) {
            syncpt_used[i] = 1;
            return i;
        }
    rt_fatal("switch1: nvdrv: out of syncpoints");
}

static uint32_t syncpt_now(uint32_t id) { return __atomic_load_n(&syncpt[id], __ATOMIC_ACQUIRE); }
static int fence_reached(uint32_t id, uint32_t value) { return (int32_t)(syncpt_now(id) - value) >= 0; }
// Whether some submission will reach the fence: it names a value handed out.
static int fence_known(uint32_t id, uint32_t value) { return (int32_t)(syncpt_max[id] - value) >= 0; }

#define MAX_NV_EVENTS 64
static KObj *nv_events[MAX_NV_EVENTS]; // registered event slots; with klock held

// The fence each event slot waits for, with syncpt_lock held: armed by an asynchronous wait that
// timed out, until it is reached or the wait is cleared.
static struct {
    int armed;
    uint32_t id, value;
} armed[MAX_NV_EVENTS];

// Signals the armed slots whose fence is reached, with syncpt_lock held.
static void armed_signal(void) {
    for (int i = 0; i < MAX_NV_EVENTS; i++)
        if (armed[i].armed && fence_reached(armed[i].id, armed[i].value)) {
            armed[i].armed = 0;
            pthread_mutex_lock(&klock);
            if (nv_events[i]) event_signal(nv_events[i]);
            pthread_mutex_unlock(&klock);
        }
}

void nvdrv_syncpt_reach(uint32_t id, uint32_t inc) {
    pthread_mutex_lock(&syncpt_lock);
    __atomic_add_fetch(&syncpt[id], inc, __ATOMIC_RELEASE);
    armed_signal();
    pthread_cond_broadcast(&syncpt_moved);
    pthread_mutex_unlock(&syncpt_lock);
}

// Hands out `inc` increments of syncpoint `id` for work just done; returns the fence value.
static uint32_t syncpt_submit(uint32_t id, uint32_t inc) {
    syncpt_max[id] += inc;
    if (inc) nvdrv_syncpt_reach(id, inc);
    return syncpt_max[id];
}

// Waits up to `ms` milliseconds (~0: no limit) for the fence, with nv_lock held, which is let go
// meanwhile so the GPU's submissions go on. Returns whether it was reached.
static int fence_wait(uint32_t id, uint32_t value, uint32_t ms) {
    if (fence_reached(id, value)) return 1;
    if (!ms) return 0;
    uint64_t wt0 = pal_now_ns();
    uint64_t until = pal_now_ns() + (uint64_t)(ms == ~0u ? 10000 : ms) * 1000000;
    pthread_mutex_unlock(&nv_lock);
    pthread_mutex_lock(&syncpt_lock);
    if (!syncpt_moved_init) {
        // Before the first wait; broadcasts before it are under the same lock and wake no one.
        pal_cond_init(&syncpt_moved);
        syncpt_moved_init = 1;
    }
    int timed_out = 0;
    while (!fence_reached(id, value) && !timed_out) timed_out = pal_cond_wait_until(&syncpt_moved, &syncpt_lock, until);
    pthread_mutex_unlock(&syncpt_lock);
    pthread_mutex_lock(&nv_lock);
    uint64_t waited = pal_now_ns() - wt0;
    perf_note_fence(waited);
    perf_note_block(waited);
    if (!fence_reached(id, value) && ms == ~0u)
        rt_fatal("switch1: nvdrv: syncpoint %u has not reached %u (at %u) after 10 s of GPU work", id, value, syncpt_now(id));
    return fence_reached(id, value);
}

// ---- nvhost-ctrl: syncpoint waits and their events --------------------------------------------

static KObj *nv_event_slot(uint32_t slot) {
    pthread_mutex_lock(&klock);
    if (!nv_events[slot]) nv_events[slot] = event_new("nvdrv ctrl event");
    KObj *e = nv_events[slot];
    pthread_mutex_unlock(&klock);
    return e;
}

static uint32_t ctrl_ioctl(uint32_t group, uint32_t nr, uint8_t *a) {
    if (group != 0) return 0xffffffff;
    uint32_t w[4];
    memcpy(w, a, sizeof w);
    switch (nr) {
    case 0x1b: // NvOsGetConfigU32(domain, parameter): no configuration in production
        return 0x30006;
    case 0x1c: // EventClearWait(slot)
        if ((w[0] & 0xffff) >= MAX_NV_EVENTS) return NV_BAD_PARAMETER;
        pthread_mutex_lock(&syncpt_lock);
        armed[w[0] & 0xffff].armed = 0;
        pthread_mutex_unlock(&syncpt_lock);
        pthread_mutex_lock(&klock);
        if (nv_events[w[0] & 0xffff]) event_clear(nv_events[w[0] & 0xffff]);
        pthread_mutex_unlock(&klock);
        return NV_SUCCESS;
    case 0x1d:   // EventWait {fence id, value, timeout, event value}
    case 0x1e: { // EventWaitAsync
        // EventWait blocks until the fence is reached. EventWaitAsync waits up to its timeout,
        // then arms a free registered slot (one this syncpoint used last, if it is free) and
        // returns it in the event value: slot, syncpoint << 16, bit 28 (allocated).
        uint32_t id = w[0], value = w[1];
        if (id >= MAX_SYNCPOINTS) return NV_BAD_PARAMETER;
        if (value && !fence_known(id, value))
            rt_fatal("switch1: nvdrv: a wait on syncpoint %u for %u, which no submission reaches (at %u)", id, value, syncpt_max[id]);
        if (value && !fence_wait(id, value, nr == 0x1d ? ~0u : w[2])) {
            int slot = -1;
            pthread_mutex_lock(&syncpt_lock);
            pthread_mutex_lock(&klock);
            for (int i = 0; i < 16; i++)
                if (nv_events[i] && !armed[i].armed && (slot < 0 || armed[i].id == id)) slot = i;
            if (slot >= 0) event_clear(nv_events[slot]);
            pthread_mutex_unlock(&klock);
            if (slot < 0) rt_fatal("switch1: nvdrv: an asynchronous wait on syncpoint %u with no free event slot", id);
            armed[slot].armed = 1;
            armed[slot].id = id;
            armed[slot].value = value;
            armed_signal(); // reached meanwhile
            pthread_mutex_unlock(&syncpt_lock);
            w[3] = (uint32_t)slot | id << 16 | 1u << 28;
            memcpy(a + 12, &w[3], 4);
            return NV_TIMEOUT;
        }
        w[3] = syncpt_now(id);
        memcpy(a + 12, &w[3], 4);
        return NV_SUCCESS;
    }
    case 0x1f: // EventRegister(slot)
        if (w[0] >= MAX_NV_EVENTS) return NV_BAD_PARAMETER;
        nv_event_slot(w[0]);
        return NV_SUCCESS;
    case 0x20: // EventUnregister(slot): slots keep their event
    case 0x21: // EventUnregisterBatch(mask)
        return NV_SUCCESS;
    }
    return 0xffffffff;
}

// ---- nvhost-as-gpu: the GPU's address space ---------------------------------------------------
// GPU virtual addresses: small (4 KiB) pages below the split, big pages above it. The page table
// (gmmu) maps GPU ranges to guest addresses; the GPU will read memory through it.

typedef struct {
    uint64_t va, cpu, size;
} GpuMap;

static struct {
    int initialised;
    uint32_t big_page;
    uint64_t start, split, end;
    // Allocated ranges of each region, by address: [i].va..+size (cpu unused).
    GpuMap *alloc[2];
    int nalloc[2], calloc_[2];
    // Reserved spaces (AllocSpace) and mappings (MapBufferEx), by address.
    struct Space {
        uint64_t va, size;
        uint32_t page_size;
        int sparse;
    } spaces[512];
    int nspaces;
    struct Mapping {
        uint64_t va, cpu, size;
        int fixed, big;
    } *maps;
    int nmaps, cmaps;
    GpuMap *gmmu;
    int ngmmu, cgmmu;
} as;

static void map_push(struct Mapping m) {
    if (as.nmaps == as.cmaps) {
        as.cmaps = as.cmaps ? as.cmaps * 2 : 4096;
        as.maps = realloc(as.maps, (size_t)as.cmaps * sizeof *as.maps);
        if (!as.maps) rt_fatal("switch1: nvdrv: out of memory for GPU mappings");
    }
    as.maps[as.nmaps++] = m;
}

static void ranges_insert(GpuMap **arr, int *n, int *cap, int at, GpuMap m) {
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *arr = realloc(*arr, (size_t)*cap * sizeof **arr);
        if (!*arr) rt_fatal("switch1: out of memory");
    }
    memmove(*arr + at + 1, *arr + at, (size_t)(*n - at) * sizeof **arr);
    (*arr)[at] = m;
    (*n)++;
}

// Allocates `size` bytes of GPU addresses in region r (0 small, 1 big) aligned to `align`; 0 if
// the region is full.
static uint64_t va_alloc(int r, uint64_t size, uint64_t align) {
    uint64_t lo = r ? as.split : as.start, hi = r ? as.end : as.split;
    uint64_t at = (lo + align - 1) & ~(align - 1);
    int i = 0;
    for (; i < as.nalloc[r]; i++) {
        GpuMap *m = &as.alloc[r][i];
        if (at + size <= m->va) break;
        if (m->va + m->size > at) at = (m->va + m->size + align - 1) & ~(align - 1);
    }
    if (at + size > hi) return 0;
    ranges_insert(&as.alloc[r], &as.nalloc[r], &as.calloc_[r], i, (GpuMap){at, 0, size});
    return at;
}

static void va_alloc_fixed(int r, uint64_t va, uint64_t size) {
    int i = 0;
    while (i < as.nalloc[r] && as.alloc[r][i].va < va) i++;
    ranges_insert(&as.alloc[r], &as.nalloc[r], &as.calloc_[r], i, (GpuMap){va, 0, size});
}

static void va_free(uint64_t va) {
    for (int r = 0; r < 2; r++)
        for (int i = 0; i < as.nalloc[r]; i++)
            if (as.alloc[r][i].va == va) {
                memmove(&as.alloc[r][i], &as.alloc[r][i + 1], (size_t)(as.nalloc[r] - i - 1) * sizeof(GpuMap));
                as.nalloc[r]--;
                return;
            }
    rt_fatal("switch1: nvdrv: freeing GPU address %#llx, which is not allocated", (unsigned long long)va);
}

// Counts changes to the GPU page table, so the render thread can keep translations while it holds.
uint64_t gpu_maps_generation;

// gmmu: replaces whatever [va, va + size) maps with cpu (0: unmapped).
static void gmmu_map(uint64_t va, uint64_t cpu, uint64_t size) {
    __atomic_fetch_add(&gpu_maps_generation, 1, __ATOMIC_RELAXED);
    uint64_t end = va + size;
    for (int i = 0; i < as.ngmmu; i++) {
        GpuMap *m = &as.gmmu[i];
        uint64_t mend = m->va + m->size;
        if (mend <= va || m->va >= end) continue;
        if (m->va < va && mend > end) { // split around the new range
            GpuMap tail = {end, m->cpu + (end - m->va), mend - end};
            m->size = va - m->va;
            ranges_insert(&as.gmmu, &as.ngmmu, &as.cgmmu, i + 1, tail);
            continue;
        }
        if (m->va < va) {
            m->size = va - m->va;
        } else if (mend > end) {
            m->cpu += end - m->va;
            m->size = mend - end;
            m->va = end;
        } else {
            memmove(m, m + 1, (size_t)(as.ngmmu - i - 1) * sizeof *m);
            as.ngmmu--;
            i--;
        }
    }
    if (!cpu) return;
    int i = 0;
    while (i < as.ngmmu && as.gmmu[i].va < va) i++;
    ranges_insert(&as.gmmu, &as.ngmmu, &as.cgmmu, i, (GpuMap){va, cpu, size});
}

// The GPU page table (as.gmmu) changes only with nv_lock and maps_lock held for writing. The GPU
// thread reads it with maps_lock held for reading (gpu_maps_read), nvdrv with nv_lock. Writers
// come first, so a map waits for at most the submission being run.
static pthread_rwlock_t maps_lock;
static int maps_once;

// Writers first, or a steady stream of readers (the GPU thread) holds off a map change for good:
// glibc prefers readers unless told; FreeBSD (the PS4) prefers writers already.
static void maps_init(void) {
#if defined(__GLIBC__)
    pthread_rwlockattr_t a;
    pthread_rwlockattr_init(&a);
    pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&maps_lock, &a);
#else
    pthread_rwlock_init(&maps_lock, NULL);
#endif
}

void gpu_maps_read(int lock) {
    rt_once(&maps_once, maps_init);
    if (lock) pthread_rwlock_rdlock(&maps_lock);
    else pthread_rwlock_unlock(&maps_lock);
}

// The mapping that holds va or comes after it. Draws look up a few hundred mappings many times
// each, so a small table per thread, indexed by 64 KiB block, remembers the last mapping found
// there. A stale entry fails the bounds check.
static _Thread_local int gmmu_recent[256];
static int gmmu_find(uint64_t va) {
    int *slot = &gmmu_recent[(va >> 16) & 255], l = *slot;
    if (l < as.ngmmu && as.gmmu[l].va <= va && va < as.gmmu[l].va + as.gmmu[l].size) return l;
    int lo = 0, hi = as.ngmmu;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (as.gmmu[mid].va + as.gmmu[mid].size <= va) lo = mid + 1;
        else hi = mid;
    }
    *slot = lo;
    return lo;
}

int gpu_mapping(uint64_t va, uint64_t out[3]) {
    int i = gmmu_find(va);
    if (i == as.ngmmu || as.gmmu[i].va > va) return 0;
    out[0] = as.gmmu[i].va, out[1] = as.gmmu[i].va + as.gmmu[i].size, out[2] = as.gmmu[i].cpu;
    return 1;
}

uint64_t gpu_mapped(uint64_t va, uint64_t size) {
    int i = gmmu_find(va);
    if (i == as.ngmmu || as.gmmu[i].va > va) return 0;
    uint64_t left = as.gmmu[i].va + as.gmmu[i].size - va;
    return left < size ? left : size;
}

int gpu_maps_host(uint64_t cpu, uint64_t size) {
    int found = 0;
    pthread_mutex_lock(&nv_lock);
    for (int i = 0; i < as.ngmmu && !found; i++)
        found = as.gmmu[i].cpu && as.gmmu[i].cpu < cpu + size && cpu < as.gmmu[i].cpu + as.gmmu[i].size;
    pthread_mutex_unlock(&nv_lock);
    return found;
}

void *gpu_translate(uint64_t va, uint64_t size) {
    int lo = gmmu_find(va);
    if (lo == as.ngmmu || as.gmmu[lo].va > va || va + size > as.gmmu[lo].va + as.gmmu[lo].size)
        rt_fatal("switch1: gpu: access to GPU address %#llx (%#llx bytes), which is not mapped", (unsigned long long)va,
                 (unsigned long long)size);
    return (void *)(as.gmmu[lo].cpu + (va - as.gmmu[lo].va));
}

static uint32_t as_ioctl(uint32_t group, uint32_t nr, uint8_t *a, uint32_t size, Buf out2) {
    if (group != 'A') return 0xffffffff;
    uint32_t w[16];
    memcpy(w, a, sizeof w);
    uint64_t q[8];
    memcpy(q, a, sizeof q);
    switch (nr) {
    case 0x01: // BindChannel(fd)
        return NV_SUCCESS;
    case 0x09: { // AllocAsEx {flags, as fd, big page size, pad, va start, va end, va split}
        if (as.initialised) return NV_INVALID_STATE;
        as.big_page = 0x20000;
        if (w[2]) {
            if (w[2] & (w[2] - 1) || !(w[2] & 0x30000)) return NV_BAD_VALUE;
            as.big_page = w[2];
        }
        as.start = (uint64_t)as.big_page << 10;
        as.split = 1ull << 34;
        as.end = 1ull << 37;
        if (q[2]) as.start = q[2], as.end = q[3], as.split = q[4];
        as.initialised = 1;
        return NV_SUCCESS;
    }
    case 0x02: { // AllocSpace {pages, page size, flags, pad, offset or alignment}
        if (!as.initialised) return NV_BAD_VALUE;
        uint32_t pages = w[0], page = w[1], flags = w[2];
        if (page != 0x1000 && page != as.big_page) return NV_BAD_VALUE;
        int r = page != 0x1000;
        uint64_t bytes = (uint64_t)pages * page, va = q[2];
        if (flags & 1) va_alloc_fixed(r, va, bytes);
        else if (!(va = va_alloc(r, bytes, page))) return NV_INSUFFICIENT_MEMORY;
        if (as.nspaces == 512) rt_fatal("switch1: nvdrv: too many GPU address spaces");
        as.spaces[as.nspaces++] = (struct Space){va, bytes, page, (int)(flags >> 1 & 1)};
        memcpy(a + 16, &va, 8);
        return NV_SUCCESS;
    }
    case 0x03: { // FreeSpace {offset, pages, page size}
        for (int i = 0; i < as.nspaces; i++)
            if (as.spaces[i].va == q[0]) {
                struct Space s = as.spaces[i];
                if (s.page_size != w[3] || s.size != (uint64_t)w[2] * w[3]) return NV_BAD_VALUE;
                for (int m = 0; m < as.nmaps; m++)
                    if (as.maps[m].va >= s.va && as.maps[m].va < s.va + s.size) {
                        as.maps[m--] = as.maps[--as.nmaps];
                    }
                gmmu_map(s.va, 0, s.size);
                va_free(s.va);
                as.spaces[i] = as.spaces[--as.nspaces];
                return NV_SUCCESS;
            }
        return NV_BAD_VALUE;
    }
    case 0x05: { // UnmapBuffer(offset)
        for (int i = 0; i < as.nmaps; i++)
            if (as.maps[i].va == q[0]) {
                struct Mapping m = as.maps[i];
                if (!m.fixed) va_free(m.va);
                gmmu_map(m.va, 0, m.size);
                as.maps[i] = as.maps[--as.nmaps];
                break;
            }
        return NV_SUCCESS;
    }
    case 0x06: { // MapBufferEx {flags, kind, handle, page size, buffer offset, size, offset}
        if (!as.initialised) return NV_BAD_VALUE;
        uint32_t flags = w[0];
        uint64_t buf_off = q[2], map_size = q[3], va = q[4];
        if (flags & 0x100) { // remap within an existing mapping
            for (int i = 0; i < as.nmaps; i++)
                if (as.maps[i].va == va) {
                    if (as.maps[i].size < map_size) return NV_BAD_VALUE;
                    gmmu_map(va + buf_off, as.maps[i].cpu + buf_off, map_size);
                    return NV_SUCCESS;
                }
            return NV_BAD_VALUE;
        }
        NvMap *h = nvmap_get(w[2]);
        if (!h) return NV_BAD_VALUE;
        uint64_t cpu = h->addr + buf_off, bytes = map_size ? map_size : h->orig_size;
        int big = (h->align & (as.big_page - 1)) == 0;
        if (flags & 1) {
            map_push((struct Mapping){va, cpu, bytes, 1, big});
            gmmu_map(va, cpu, bytes);
        } else {
            uint64_t page = big ? as.big_page : 0x1000, aligned = (bytes + page - 1) & ~(page - 1);
            if (!(va = va_alloc(big, aligned, page))) return NV_INSUFFICIENT_MEMORY;
            map_push((struct Mapping){va, cpu, aligned, 0, big});
            gmmu_map(va, cpu, aligned);
            memcpy(a + 32, &va, 8);
        }
        return NV_SUCCESS;
    }
    case 0x08: { // GetVaRegions {buffer address, buffer size, pad, regions[2]}
        if (!as.initialised) return NV_BAD_VALUE;
        uint8_t reg[0x30] = {0};
        uint64_t small_pages = (as.split - as.start) >> 12, big_pages = (as.end - as.split) / as.big_page;
        uint32_t ps = 0x1000;
        memcpy(reg, &as.start, 8);
        memcpy(reg + 8, &ps, 4);
        memcpy(reg + 16, &small_pages, 8);
        memcpy(reg + 0x18, &as.split, 8);
        memcpy(reg + 0x20, &as.big_page, 4);
        memcpy(reg + 0x28, &big_pages, 8);
        w[2] = 0x30;
        memcpy(a + 8, &w[2], 4);
        memcpy(a + 16, reg, 0x30);
        if (out2.size) memcpy((void *)out2.addr, reg, out2.size < 0x30 ? out2.size : 0x30);
        return NV_SUCCESS;
    }
    case 0x14: { // Remap: entries {flags u16, kind u16, handle, handle offset, as offset, pages}
        if (!as.initialised) return NV_BAD_VALUE;
        for (uint32_t off = 0; off + 20 <= size; off += 20) {
            uint32_t e[5];
            memcpy(e, a + off, 20);
            uint64_t va = (uint64_t)e[3] * as.big_page, bytes = (uint64_t)e[4] * as.big_page;
            if (!e[1]) {
                gmmu_map(va, 0, bytes); // sparse: no memory behind it
                continue;
            }
            NvMap *h = nvmap_get(e[1]);
            if (!h) return NV_BAD_VALUE;
            gmmu_map(va, h->addr + (uint64_t)e[2] * as.big_page, bytes);
        }
        return NV_SUCCESS;
    }
    }
    return 0xffffffff;
}

// ---- nvhost-gpu: command channels ------------------------------------------------------------
// A submission is queued for the GPU thread (rt/src/gpu.rs), which runs its command lists after
// the ioctl returns; its fence is reached when that work is done.

typedef struct {
    uint32_t syncpt;
    uint64_t user_data;
} Channel;
static Channel channels[MAX_FDS];

static uint32_t gpu_ioctl(int fd, uint32_t group, uint32_t nr, uint8_t *a, Buf in2) {
    Channel *ch = &channels[fd];
    uint32_t w[8];
    memcpy(w, a, sizeof w);
    if (group == 'H') {
        switch (nr) {
        case 0x01: // SetNvmapFd
        case 0x03: // SetTimeout
        case 0x0b: // ZcullBind
        case 0x0c: // SetErrorNotifier
        case 0x0d: // SetPriority
        case 0x1d: // SetTimeslice
            return NV_SUCCESS;
        case 0x09: // AllocObjCtx {class, flags, out object id}
            w[1] = 0;
            memcpy(a + 4, &w[1], 4);
            return NV_SUCCESS;
        case 0x18:   // AllocGpfifoEx {entries, jobs, flags, out fence, reserved}
        case 0x1a: { // AllocGpfifoEx2
            uint32_t f[2] = {ch->syncpt, syncpt_max[ch->syncpt]};
            memcpy(a + 12, f, 8);
            return NV_SUCCESS;
        }
        case 0x08:   // SubmitGpfifo {entries address, count, flags, fence}
        case 0x1b: { // SubmitGpfifo with the entries inline
            uint32_t flags = w[3];
            if ((flags & 1) && (flags & 0x100)) return NV_BAD_PARAMETER;
            // Submissions run in order on one host queue: a fence some earlier one reaches is
            // reached before this one's work starts.
            if ((flags & 1) && w[4] < MAX_SYNCPOINTS && !fence_known(w[4], w[5]))
                rt_fatal("switch1: nvdrv: a submission waits on syncpoint %u for %u, which no submission reaches", w[4], w[5]);
            uint32_t n = w[2];
            const uint64_t *e = nr == 0x1b ? (const uint64_t *)in2.addr : (const uint64_t *)(a + 0x18);
            uint64_t avail = nr == 0x1b ? in2.size : 0x10000 - 0x18;
            if ((uint64_t)n * 8 > avail) rt_fatal("switch1: nvdrv: a submission of %u entries with room for %llu", n, (unsigned long long)(avail / 8));
            uint32_t inc = (flags & 2 ? 2 : 0) + (flags & 0x100 ? w[5] : 0);
            syncpt_max[ch->syncpt] += inc;
            int prof = perf_active() && perf_main_thread();
            uint64_t q0 = prof ? pal_now_ns() : 0;
            gpu_queue(e, n, ch->syncpt, inc);
            if (prof) perf_gpu_queue_note(pal_now_ns() - q0);
            uint32_t f[3] = {0, ch->syncpt, syncpt_max[ch->syncpt]};
            memcpy(a + 12, f, 12);
            return NV_SUCCESS;
        }
        }
    } else if (group == 'G') {
        switch (nr) {
        case 0x14: // SetClientData
            memcpy(&ch->user_data, a, 8);
            return NV_SUCCESS;
        case 0x15: // GetClientData
            memcpy(a, &ch->user_data, 8);
            return NV_SUCCESS;
        }
    } else if (group == 0 && nr == 0x03) { // GetWaitbase
        memset(a + 4, 0, 4);
        return NV_SUCCESS;
    }
    return 0xffffffff;
}

// ---- nvhost-nvdec, nvhost-vic: host1x channels to the video engines -----------------------------
// A submission is command buffers (nvmap handles) for the decoder or the image compositor and
// syncpoint increments, whose fences it returns. The command buffers run at once (video.c), so the
// fences are reached when the ioctl returns, like the GPU's.

static uint32_t next_iova = 0x10000000; // video engine addresses: 32 bits, never reused

static uint32_t host1x_ioctl(int fd, uint32_t group, uint32_t nr, uint8_t *a, uint32_t size) {
    uint32_t w[4];
    memcpy(w, a, sizeof w);
    if (group == 'H' && nr == 0x01) return NV_SUCCESS; // SetNvmapFd
    if (group != 0) return 0xffffffff;
    switch (nr) {
    case 0x01: { // Submit {command buffers, relocations, syncpoint increments, fences} then the
                 // arrays: command buffers {handle, offset, words}, relocations (16 bytes), their
                 // shifts (4), increments {syncpoint, count, -, -, -}, fence thresholds (4)
        uint64_t at = 16 + (uint64_t)w[0] * 12 + (uint64_t)w[1] * 20;
        uint64_t fences = at + (uint64_t)w[2] * 20;
        if (fences + (uint64_t)w[3] * 4 > size || w[3] < w[2])
            rt_fatal("switch1: nvdrv: a host1x submission of %u bytes does not hold its arrays", size);
        for (uint32_t i = 0; i < w[0]; i++) {
            uint32_t cb[3];
            memcpy(cb, a + 16 + i * 12, 12);
            NvMap *m = nvmap_get(cb[0]);
            if (!m || !m->allocated) return NV_BAD_VALUE;
            if ((uint64_t)cb[1] + (uint64_t)cb[2] * 4 > m->size) return NV_BAD_PARAMETER;
            const uint32_t *words = (const uint32_t *)(m->addr + cb[1]);
            if (getenv("THESEUS_TRACE_VIDEO")) {
                rt_log("[video] %s submit cmdbuf handle %u +%#x, %u words\n", dev_name(fds[fd]), cb[0], cb[1], cb[2]);
                for (uint32_t k = 0; k < cb[2]; k++) rt_log("[video]   %08x\n", words[k]);
            }
            video_run(fd, fds[fd] == DEV_VIC, words, cb[2]);
        }
        for (uint32_t i = 0; i < w[2]; i++) {
            uint32_t inc[2];
            memcpy(inc, a + at + i * 20, 8);
            if (inc[0] >= MAX_SYNCPOINTS) return NV_BAD_VALUE;
            uint32_t v = syncpt_submit(inc[0], inc[1]);
            memcpy(a + fences + i * 4, &v, 4);
        }
        return NV_SUCCESS;
    }
    case 0x02: // GetSyncpoint {index; out syncpoint}
        memcpy(a + 4, &channels[fd].syncpt, 4);
        return NV_SUCCESS;
    case 0x03: // GetWaitbase {-; out 0}
        memset(a + 4, 0, 4);
        return NV_SUCCESS;
    case 0x07: // SetSubmitTimeout
        return NV_SUCCESS;
    case 0x09:   // MapBuffer {entries, -, -} then entries {handle, out address}
    case 0x0a: { // UnmapBuffer: pinned handles keep their address
        if (12 + (uint64_t)w[0] * 8 > size) return NV_BAD_PARAMETER;
        for (uint32_t i = 0; i < w[0]; i++) {
            uint8_t *e = a + 12 + i * 8;
            uint32_t h;
            memcpy(&h, e, 4);
            NvMap *m = nvmap_get(h);
            if (!m) return NV_BAD_VALUE;
            if (nr == 0x0a) {
                memset(e, 0, 8);
                continue;
            }
            if (!m->iova) {
                if ((uint64_t)next_iova + m->size > 0xffffffffull) rt_fatal("switch1: nvdrv: out of video engine addresses");
                m->iova = next_iova;
                next_iova += m->size;
            }
            memcpy(e + 4, &m->iova, 4);
        }
        if (nr == 0x0a) memset(a, 0, 12);
        return NV_SUCCESS;
    }
    case 0x23: { // GetClkRate {out rate, module}
        uint32_t c[2] = {614400000, 0};
        memcpy(a, c, 8);
        return NV_SUCCESS;
    }
    }
    return 0xffffffff;
}

// ---- dispatch --------------------------------------------------------------------------------

// Ioctl2 adds an input buffer after the argument (in2), Ioctl3 an output buffer (out2). The
// argument is the whole input buffer (some ioctls take a variable array after the fixed part).
static uint32_t ioctl(int fd, uint32_t code, Buf in, Buf out, Buf in2, Buf out2) {
    int dev = fd > 0 && fd < MAX_FDS ? fds[fd] : 0;
    if (!dev) return NV_BAD_VALUE;
    int prof = perf_active() && perf_main_thread();
    uint64_t t0 = prof ? pal_now_ns() : 0;
    uint32_t size = (code >> 16) & 0x3fff, nr = code & 0xff, group = (code >> 8) & 0xff;
    // Only the calling thread needs scratch space, and only for this ioctl. A static TLS
    // buffer charges every host thread for 64 KiB even if it never calls the driver.
    uint8_t arg[0x10000];
    uint64_t in_size = code >> 30 & 1 ? (in.size > size ? in.size : size) : size;
    if (in_size > sizeof arg) rt_fatal("switch1: nvdrv: ioctl %#x argument of %llu bytes", code, (unsigned long long)in_size);
    memset(arg, 0, in_size > out.size ? in_size : out.size < sizeof arg ? out.size : sizeof arg);
    if (code >> 30 & 1) memcpy(arg, (const void *)in.addr, in.size < in_size ? in.size : in_size);
    // Only SubmitGpfifo takes its entries inline.
    if (in2.size && !(dev == DEV_GPU && group == 'H' && nr == 0x1b)) rt_fatal("switch1: nvdrv: %s ioctl %#x with an inline input is not implemented", dev_name(dev), code);
    static int trace = -1;
    if (trace < 0) trace = getenv("THESEUS_TRACE_NV") != NULL;
    if (trace) rt_log("[nv] %s %#x\n", dev_name(dev), code);
    uint32_t rc = 0xffffffff;
    uint64_t l0 = prof ? pal_now_ns() : 0;
    pthread_mutex_lock(&nv_lock);
    if (prof) perf_nv_lock_note(pal_now_ns() - l0);
    switch (dev) {
    case DEV_NVMAP: if (group == 0x01) rc = nvmap_ioctl(nr, arg); break;
    case DEV_CTRL: rc = ctrl_ioctl(group, nr, arg); break;
    case DEV_CTRL_GPU: rc = ctrl_gpu_ioctl(group, nr, arg, out2); break;
    case DEV_AS_GPU:
        rt_once(&maps_once, maps_init);
        pthread_rwlock_wrlock(&maps_lock);
        rc = as_ioctl(group, nr, arg, (uint32_t)in_size, out2);
        pthread_rwlock_unlock(&maps_lock);
        break;
    case DEV_GPU: rc = gpu_ioctl(fd, group, nr, arg, in2); break;
    case DEV_NVDEC:
    case DEV_VIC: rc = host1x_ioctl(fd, group, nr, arg, (uint32_t)in_size); break;
    }
    pthread_mutex_unlock(&nv_lock);
    if (rc == 0xffffffff)
        rt_fatal("switch1: nvdrv: %s ioctl %#x (group %#x, command %#x, %u bytes) is not implemented",
                 dev_name(dev), code, group, nr, size);
    if (code >> 31) memcpy((void *)out.addr, arg, out.size < sizeof arg ? out.size : sizeof arg);
    if (prof) perf_nv_note(dev, group, nr, pal_now_ns() - t0);
    return rc;
}

// QueryEvent(fd, event id): nvhost-ctrl's events are its registered slots; the other devices'
// (error notifiers and the like) never fire.
static KObj *query_event(int fd, uint32_t id) {
    int dev = fd > 0 && fd < MAX_FDS ? fds[fd] : 0;
    if (dev == DEV_CTRL) {
        uint32_t slot = id >> 28 & 1 ? id & 0xf : id & 0xffff; // allocated: partial slot
        if (slot >= MAX_NV_EVENTS) return NULL;
        return nv_event_slot(slot);
    }
    if (dev == DEV_CTRL_GPU || dev == DEV_GPU || dev == DEV_NVDEC || dev == DEV_VIC) return event_new("nvdrv device event");
    return NULL;
}

static void nvdrv_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // Open(path) -> fd, result
        Buf b = buf_in(r, 0);
        char path[64] = {0};
        memcpy(path, (const char *)b.addr, b.size < sizeof path - 1 ? b.size : sizeof path - 1);
        int dev = 0;
        for (size_t i = 0; i < sizeof dev_paths / sizeof dev_paths[0]; i++)
            if (strcmp(path, dev_paths[i].path) == 0) dev = dev_paths[i].dev;
        if (!dev) rt_fatal("switch1: nvdrv: device %s is not implemented", path);
        pthread_mutex_lock(&nv_lock);
        int fd = 1;
        while (fd < MAX_FDS && fds[fd]) fd++;
        if (fd == MAX_FDS) rt_fatal("switch1: nvdrv: too many open devices");
        fds[fd] = dev;
        if (dev == DEV_GPU || dev == DEV_NVDEC || dev == DEV_VIC) channels[fd] = (Channel){syncpt_alloc(), 0};
        pthread_mutex_unlock(&nv_lock);
        out_u32(r, (uint32_t)fd);
        out_u32(r, NV_SUCCESS);
        return;
    }
    case 1: // Ioctl(fd, code) in -> out
        out_u32(r, ioctl((int)in_u32(r, 0), in_u32(r, 4), buf_in(r, 0), buf_out(r, 0), (Buf){0, 0}, (Buf){0, 0}));
        return;
    case 11: // Ioctl2(fd, code) in, in2 -> out
        out_u32(r, ioctl((int)in_u32(r, 0), in_u32(r, 4), buf_in(r, 0), buf_out(r, 0), buf_in(r, 1), (Buf){0, 0}));
        return;
    case 12: // Ioctl3(fd, code) in -> out, out2
        out_u32(r, ioctl((int)in_u32(r, 0), in_u32(r, 4), buf_in(r, 0), buf_out(r, 0), (Buf){0, 0}, buf_out(r, 1)));
        return;
    case 2: { // Close(fd)
        uint32_t fd = in_u32(r, 0);
        pthread_mutex_lock(&nv_lock);
        int ok = fd > 0 && fd < MAX_FDS && fds[fd];
        if (ok && fds[fd] == DEV_GPU) syncpt_used[channels[fd].syncpt] = 0;
        if (ok) fds[fd] = 0;
        pthread_mutex_unlock(&nv_lock);
        out_u32(r, ok ? NV_SUCCESS : NV_BAD_VALUE);
        return;
    }
    case 4: { // QueryEvent(fd, event id)
        KObj *e = query_event((int)in_u32(r, 0), in_u32(r, 4));
        if (!e) {
            out_u32(r, NV_BAD_VALUE);
            return;
        }
        out_copy_handle(r, handle_open(e));
        out_u32(r, NV_SUCCESS);
        return;
    }
    case 3: // Initialize(transfer memory size, process, transfer memory): work memory unused
    case 8: // SetAruid
        out_u32(r, NV_SUCCESS);
        return;
    case 13: // SetGraphicsFirmwareMemoryMarginEnabled: no firmware memory to budget
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_nvdrv_open(void) { return sobj_new("nvdrv", nvdrv_handle, NULL); }
