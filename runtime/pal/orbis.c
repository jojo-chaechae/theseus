// PAL for the PS4 (Orbis OS, based on FreeBSD 9): a payload of the console's ELF loader, or with
// THESEUS_PAL_ORBIS_APP an installed application (docs/dev/ps4.md).
//
// The program links against the console's own libkernel and C library (libSceLibcInternal), which
// bind their symbols by name when it loads. The headers the ps4 target compiles with are
// OpenOrbis's musl ones, whose constants and structures are Linux's, so this file includes none of
// the OS headers and declares the FreeBSD calls and values it uses itself.
//
// The ELF loader runs no initializers and sets up no ELF TLS; it calls the entry point (_start
// below) with the process's stdout and stderr on the TCP connection the program came in on. An
// application starts at OpenOrbis's crt1, which calls __libc_start_main below; its output has
// nowhere to go, so it waits for a connection on THESEUS_LOG_PORT and writes there. Its anonymous
// mappings come from the small flexible memory budget, so guest memory comes from direct memory.
#include "theseus/pal.h"

#include <stdint.h>

uint64_t pal_maps_generation;

typedef long fb_ssize_t;

// FreeBSD (amd64) values.
enum {
    FB_PROT_READ = 1,
    FB_PROT_WRITE = 2,
    FB_MAP_SHARED = 1,
    FB_MAP_PRIVATE = 2,
    FB_MAP_ANON = 0x1000,
    FB_O_RDONLY = 0,
    FB_O_RDWR = 2,
    FB_O_CREAT = 0x200,
    FB_O_EXCL = 0x800,
    FB_O_CLOEXEC = 0x100000,
    FB_S_IFMT = 0170000,
    FB_S_IFDIR = 0040000,
    FB_S_IFREG = 0100000,
    FB_SEEK_END = 2,
    FB_EEXIST = 17,
    FB_EINTR = 4,
    FB_EINVAL = 22,
    FB_ETIMEDOUT = 60,
    FB_CLOCK_REALTIME = 0,
    FB_CLOCK_MONOTONIC = 4,
    FB_SIGBUS = 10,
    FB_SIGSEGV = 11,
    FB_SIGPROF = 27,
    FB_SIGUSR1 = 30,
    FB_SA_RESTART = 0x2,
    FB_SA_NODEFER = 0x10,
    FB_SA_SIGINFO = 0x40,
    FB_UMTX_OP_WAIT_UINT_PRIVATE = 15,
    FB_UMTX_OP_WAKE_PRIVATE = 16,
};

struct fb_timespec {
    int64_t tv_sec, tv_nsec;
};

struct fb_sigaction {
    void (*handler)(int, void *, void *);
    int flags;
    uint32_t mask[4];
};

// siginfo_t.si_addr, and the saved rip in ucontext_t. The console's signal frame has 64 bytes
// before mcontext_t; mc_rip is word 20 of mcontext_t (after mc_onstack, the 15 general registers,
// and the trapno/fs/gs, addr, flags/es/ds and err words).
enum { FB_SI_ADDR = 24, FB_UC_RIP = 64 + 20 * 8 };

// FreeBSD 9's struct stat: st_mode (16 bits) and st_size; and struct dirent's d_name (after a
// 32-bit d_fileno, d_reclen, d_type and d_namlen).
enum { FB_STAT_SIZE = 120, FB_ST_MODE = 8, FB_ST_SIZE = 72, FB_D_NAME = 8 };

// libkernel
int stat(const char *path, void *st);
int lstat(const char *path, void *st);
int fstat(int fd, void *st);
void *mmap(void *addr, uint64_t len, int prot, int flags, int fd, int64_t off);
int munmap(void *addr, uint64_t len);
int shm_open(const char *path, int flags, int mode);
int ftruncate(int fd, int64_t len);
int open(const char *path, int flags, ...);
int64_t lseek(int fd, int64_t off, int whence);
int close(int fd);
int clock_gettime(int clock, struct fb_timespec *ts);
int *__error(void);
int _umtx_op(void *obj, int op, unsigned long val, void *uaddr, void *uaddr2);
int getpagesize(void);
int sigaction(int sig, const struct fb_sigaction *sa, struct fb_sigaction *old);
int raise(int sig);
int pthread_key_create(int *key, void (*destructor)(void *));
void *pthread_getspecific(int key);
int pthread_setspecific(int key, const void *value);
// The attribute object is a pointer on FreeBSD; the condition variable's and the mutex's storage
// is the caller's (pthread_cond_t, pthread_mutex_t: larger in the headers than a pointer).
int pthread_condattr_init(void **a);
int pthread_condattr_setclock(void **a, int clock);
int pthread_condattr_destroy(void **a);
int pthread_cond_init(void *c, void **a);
int pthread_cond_timedwait(void *c, void *m, const struct fb_timespec *abstime);
int nanosleep(const struct fb_timespec *t, struct fb_timespec *left);
fb_ssize_t write(int fd, const void *buf, uint64_t n);
int sched_yield(void);
_Noreturn void _exit(int code);
// libSceLibcInternal
int snprintf(char *s, uint64_t n, const char *fmt, ...);
void *memset(void *s, int c, uint64_t n);
void *memmove(void *d, const void *s, uint64_t n);
void *memcpy(void *d, const void *s, uint64_t n);
void *opendir(const char *path);
void *readdir(void *dir);
int closedir(void *dir);

size_t pal_page_size(void) {
    static size_t page;
    if (!page) page = (size_t)getpagesize();
    return page;
}

// An application's stacks share 440 MiB of flexible memory with its image and shared mappings.
// At 8 MiB per guest thread pthread_create fails before the first frame.
#ifdef THESEUS_PAL_ORBIS_APP
size_t pal_thread_stack_size(void) { return 2u << 20; }
#else
size_t pal_thread_stack_size(void) { return 8u << 20; }
#endif

#ifdef THESEUS_PAL_ORBIS_APP
// Direct memory, in 16 KiB pages kept on a free stack and taken from the system in 64 MiB pieces
// as needed. A guest mapping is made of runs of physical pages; unmapping returns its pages.
//
// Mappings are committed lazily: pal_map_fixed reserves the address range and records it, and the
// first access to a page faults and maps a free page there, zero-filled. Direct memory is all the
// console has (no demand paging), and a Switch title sizes its heap to the whole application pool
// whether or not it touches it. The kernel does not fault on behalf of system calls (they fail with
// EFAULT) and the GPU cannot fault at all, so memory they reach goes through pal_prefault first.

enum {
    DM_PAGE = 16 << 10,
    DM_PIECE = 64 << 20,
    DM_PROT_CPU_RW = 3,
    DM_PROT_CPU_GPU_RW = 0x33,
    DM_MAP_FIXED = 0x10,
    DM_MAP_NO_OVERWRITE = 0x80,
    DM_WB_ONION = 0,
};

uint64_t sceKernelGetDirectMemorySize(void);
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, uint64_t len, uint64_t align, int type, int64_t *phys);
int sceKernelReleaseDirectMemory(int64_t phys, uint64_t len);
int sceKernelMapDirectMemory(void **addr, uint64_t len, int prot, int flags, int64_t phys, uint64_t align);
int sceKernelReserveVirtualRange(void **addr, uint64_t len, int flags, uint64_t align);
int sceKernelDebugOutText(int channel, const char *text);

struct dm_query {
    uint64_t start, end;
    int64_t offset;
    int prot, type;
    uint32_t bits; // isFlexibleMemory, isDirectMemory, isStack, isPooledMemory, isCommitted
    char name[32];
};
int sceKernelVirtualQuery(const void *addr, int flags, struct dm_query *info, uint64_t size);

static struct {
    int lock;
    uint32_t *free; // physical page numbers
    uint64_t count, cap;
} dm;

static void dm_lock(void) {
    while (__atomic_exchange_n(&dm.lock, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&dm.lock, __ATOMIC_RELAXED)) sched_yield();
}
static void dm_unlock(void) { __atomic_store_n(&dm.lock, 0, __ATOMIC_RELEASE); }

// A system error (0x8002xxxx) as the error number it carries.
static int dm_errno(int r) { return r & 0xffff; }

// Under the lock: at least n free pages, or an error number.
static int dm_reserve(uint64_t n) {
    if (!dm.free) {
        dm.cap = sceKernelGetDirectMemorySize() / DM_PAGE;
        void *p = mmap(NULL, dm.cap * 4, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
        if (p == (void *)-1) return *__error();
        dm.free = p;
    }
    while (dm.count < n) {
        int64_t phys;
        int r = sceKernelAllocateDirectMemory(0, (int64_t)(dm.cap * DM_PAGE), DM_PIECE, DM_PAGE, DM_WB_ONION, &phys);
        if (r) return dm_errno(r);
        // Highest first, so that pages come off the stack in ascending runs.
        for (uint64_t i = DM_PIECE / DM_PAGE; i-- > 0;) dm.free[dm.count++] = (uint32_t)((uint64_t)phys / DM_PAGE + i);
    }
    return 0;
}

// Reserved ranges not yet wholly committed, sorted and disjoint, under the lock.
enum { LAZY_MAX = 4096 };
static struct lazy_range {
    uint64_t lo, hi;
} lazy[LAZY_MAX];
static int nlazy;

// The index of the first range that ends after addr.
static int lazy_at(uint64_t addr) {
    int lo = 0, hi = nlazy;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (lazy[mid].hi <= addr) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static int lazy_add(uint64_t lo, uint64_t hi) {
    int i = lazy_at(lo);
    int join_prev = i > 0 && lazy[i - 1].hi == lo, join_next = i < nlazy && lazy[i].lo == hi;
    if (join_prev && join_next) {
        lazy[i - 1].hi = lazy[i].hi;
        memmove(&lazy[i], &lazy[i + 1], (uint64_t)(nlazy - i - 1) * sizeof lazy[0]);
        nlazy--;
    } else if (join_prev) {
        lazy[i - 1].hi = hi;
    } else if (join_next) {
        lazy[i].lo = lo;
    } else {
        if (nlazy == LAZY_MAX) return 0;
        memmove(&lazy[i + 1], &lazy[i], (uint64_t)(nlazy - i) * sizeof lazy[0]);
        lazy[i] = (struct lazy_range){lo, hi};
        nlazy++;
    }
    return 1;
}

// Forgets [lo, hi). Splitting a range when the table is full drops its upper part: faults there
// are then reported instead of committed, which costs nothing but a missing page.
static void lazy_remove(uint64_t lo, uint64_t hi) {
    for (int i = lazy_at(lo); i < nlazy && lazy[i].lo < hi;) {
        struct lazy_range r = lazy[i];
        if (r.lo < lo && r.hi > hi) {
            lazy[i].hi = lo;
            if (nlazy < LAZY_MAX) {
                memmove(&lazy[i + 2], &lazy[i + 1], (uint64_t)(nlazy - i - 1) * sizeof lazy[0]);
                lazy[i + 1] = (struct lazy_range){hi, r.hi};
                nlazy++;
            }
            return;
        }
        if (r.lo < lo) {
            lazy[i++].hi = lo;
        } else if (r.hi > hi) {
            lazy[i].lo = hi;
            return;
        } else {
            memmove(&lazy[i], &lazy[i + 1], (uint64_t)(nlazy - i - 1) * sizeof lazy[0]);
            nlazy--;
        }
    }
}

static int dm_committed(uint64_t page) {
    struct dm_query q;
    return !sceKernelVirtualQuery((void *)page, 0, &q, sizeof q) && (q.bits & 2) && q.start <= page;
}

// Under the lock: maps n free pages at addr, which must be free or reserved, replacing a
// reservation. Returns 0 or an error number; on an error, what was mapped stays mapped.
static int dm_commit(uint64_t addr, uint64_t n, int flags, uint64_t *done_out) {
    int e = dm_reserve(n);
    uint64_t done = 0;
    while (!e && done < n) {
        uint32_t first = dm.free[dm.count - 1];
        uint64_t run = 1;
        while (done + run < n && dm.free[dm.count - 1 - run] == first + run) run++;
        void *at = (void *)(addr + done * DM_PAGE);
        int r = sceKernelMapDirectMemory(&at, run * DM_PAGE, DM_PROT_CPU_GPU_RW, flags, (int64_t)first * DM_PAGE,
                                         DM_PAGE);
        if (r) {
            e = dm_errno(r);
            break;
        }
        dm.count -= run;
        done += run;
    }
    if (done_out) *done_out = done;
    return e;
}

// From the fault handler: commits the pages of the 64 KiB around addr that lie in a lazy range.
// Returns 0 when addr is not in one (a real fault).
static int dm_fault(uint64_t addr) {
    dm_lock();
    int i = lazy_at(addr);
    if (i == nlazy || lazy[i].lo > addr) {
        dm_unlock();
        return 0;
    }
    uint64_t lo = addr & ~(uint64_t)(4 * DM_PAGE - 1), hi = lo + 4 * DM_PAGE;
    if (lo < lazy[i].lo) lo = lazy[i].lo;
    if (hi > lazy[i].hi) hi = lazy[i].hi;
    for (uint64_t p = lo; p < hi; p += DM_PAGE) {
        if (dm_committed(p)) continue; // another thread got here first, or committed earlier
        if (dm_commit(p, 1, DM_MAP_FIXED, NULL)) {
            static const char msg[] = "theseus: out of direct memory for a guest page\n";
            write(2, msg, sizeof msg - 1);
            pal_exit(70);
        }
        memset((void *)p, 0, DM_PAGE); // pages come back from earlier mappings
    }
    dm_unlock();
    return 1;
}

static void dm_unmap_range(uint64_t addr, uint64_t size);
static void on_fault(int sig, void *si, void *uc);

int pal_map_fixed(uint64_t addr, uint64_t size) {
    if ((addr | size) % DM_PAGE) return FB_EINVAL;
    static int handler;
    if (!__atomic_exchange_n(&handler, 1, __ATOMIC_ACQ_REL)) {
        // Before anything touches the range; pal_on_fault adds reporting to the same handler.
        struct fb_sigaction sa = {on_fault, FB_SA_SIGINFO | FB_SA_NODEFER, {0}};
        sigaction(FB_SIGSEGV, &sa, NULL);
    }
    void *at = (void *)addr;
    int r = sceKernelReserveVirtualRange(&at, size, DM_MAP_FIXED | DM_MAP_NO_OVERWRITE, DM_PAGE);
    if (r) return dm_errno(r);
    dm_lock();
    int ok = lazy_add(addr, addr + size);
    if (!ok) {
        // No room to record it: commit it all now.
        uint64_t done;
        int e = dm_commit(addr, size / DM_PAGE, DM_MAP_FIXED, &done);
        dm_unlock();
        if (e) {
            dm_unmap_range(addr, size);
            return e;
        }
        memset((void *)addr, 0, size);
        return 0;
    }
    dm_unlock();
    return 0;
}

void pal_prefault(const void *addr, uint64_t size) {
    if (!size) return;
    for (uint64_t p = (uint64_t)addr & ~(uint64_t)(DM_PAGE - 1); p < (uint64_t)addr + size; p += DM_PAGE)
        (void)*(volatile const char *)p;
}

// Returns the direct memory pages of [addr, addr + size) to the free stack and unmaps the range.
static void dm_unmap_range(uint64_t addr, uint64_t size) {
    __atomic_fetch_add(&pal_maps_generation, 1, __ATOMIC_RELAXED);
    uint64_t end = addr + size;
    dm_lock();
    lazy_remove(addr, end);
    for (uint64_t a = addr; a < end;) {
        struct dm_query q;
        if (sceKernelVirtualQuery((void *)a, 1, &q, sizeof q) || q.start >= end) break; // the next mapping
        uint64_t lo = q.start > a ? q.start : a, hi = q.end < end ? q.end : end;
        if (q.bits & 2)
            for (uint64_t p = lo; p < hi; p += DM_PAGE) dm.free[dm.count++] = (uint32_t)((uint64_t)(q.offset + (int64_t)(p - q.start)) / DM_PAGE);
        a = hi;
    }
    dm_unlock();
    munmap((void *)addr, size);
}

void pal_unmap(uint64_t addr, uint64_t size) { dm_unmap_range(addr, size); }

void *pal_map(size_t size) {
    void *p = mmap(NULL, size, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
    return p == (void *)-1 ? NULL : p;
}
#else
int pal_map_fixed(uint64_t addr, uint64_t size) {
    // As a hint, which FreeBSD honors when the range is free: MAP_FIXED would replace a mapping.
    void *p = mmap((void *)addr, size, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
    if (p == (void *)-1) return *__error();
    if ((uint64_t)p != addr) {
        munmap(p, size);
        return FB_EEXIST;
    }
    return 0;
}

void *pal_map(size_t size) {
    void *p = mmap(NULL, size, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
    return p == (void *)-1 ? NULL : p;
}

void pal_unmap(uint64_t addr, uint64_t size) {
    __atomic_fetch_add(&pal_maps_generation, 1, __ATOMIC_RELAXED);
    munmap((void *)addr, size);
}

void pal_prefault(const void *addr, uint64_t size) { (void)addr, (void)size; }
#endif

// shm_open(SHM_ANON): an object no other process can open (docs/dev/ps4.md).
int pal_shm_new(uint64_t size) {
    int fd = shm_open((const char *)1, FB_O_RDWR, 0600); // FreeBSD 9 refuses O_CLOEXEC here
    if (fd < 0) return -1;
    if (ftruncate(fd, (int64_t)size) != 0) {
        int e = *__error();
        close(fd);
        *__error() = e;
        return -1;
    }
    return fd;
}

int pal_map_shared(int shm, uint64_t size, uint64_t *addr) {
    uint64_t want = *addr; // a hint, as in pal_map_fixed
    void *p = mmap((void *)want, size, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_SHARED, shm, 0);
    if (p == (void *)-1) return *__error();
    if (want && (uint64_t)p != want) {
        munmap(p, size);
        return FB_EEXIST;
    }
    *addr = (uint64_t)p;
    return 0;
}

int pal_map_file(const char *path, const uint8_t **data, size_t *size) {
    int fd = open(path, FB_O_RDONLY);
    if (fd < 0) return *__error();
    int64_t len = lseek(fd, 0, FB_SEEK_END);
    void *p = len > 0 ? mmap(NULL, (uint64_t)len, FB_PROT_READ, FB_MAP_PRIVATE, fd, 0) : (void *)"";
    int e = *__error();
    close(fd);
    if (len < 0 || p == (void *)-1) return e;
    *data = p, *size = (size_t)len;
    return 0;
}

// The monotonic clock from the time-stamp counter: clock_gettime is a system call here, and the
// renderer and the guest's tick reads called it often enough to show in profiles. The counter is
// invariant and the same on every core; libkernel gives its rate.
uint64_t sceKernelGetTscFrequency(void);

uint64_t pal_now_ns(void) {
    static uint64_t base_ns, base_tsc, mult; // ns per tick in 32.32 fixed point
    if (!__atomic_load_n(&mult, __ATOMIC_ACQUIRE)) {
        struct fb_timespec ts;
        clock_gettime(FB_CLOCK_MONOTONIC, &ts);
        uint64_t f = sceKernelGetTscFrequency();
        if (!f) return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
        // Racing first calls compute the same rate; the base of either is a moment of the clock.
        base_tsc = __builtin_ia32_rdtsc();
        base_ns = (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
        __atomic_store_n(&mult, (uint64_t)(((unsigned __int128)1000000000u << 32) / f), __ATOMIC_RELEASE);
    }
    uint64_t d = __builtin_ia32_rdtsc() - base_tsc;
    return base_ns + (uint64_t)(((unsigned __int128)d * mult) >> 32);
}

// FreeBSD's error numbers from EAGAIN (35) to EILSEQ (86) as Linux's (0: none).
static const uint8_t linux_errno[] = {
    11,  115, 114, 88,  89, 90,  91,  92,  93,  94,  95,  96,  97, 98, 99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 40, 36, 112, 113, 39, 0,  87, 122, 116,
    66,  0,   0,   0,   0,  0,   37,  38,  0,   0,   0,  0,   0,   75, 125, 84,
};

int pal_errno(void) {
    int e = *__error();
    if (e < 35) return e;
    if (e - 35 < (int)sizeof linux_errno && linux_errno[e - 35]) return linux_errno[e - 35];
    return 5; // EIO
}

int pal_open(const char *path, int how, int mode) {
    int flags = how == PAL_OPEN_READ          ? FB_O_RDONLY
                : how == PAL_OPEN_READ_WRITE ? FB_O_RDWR
                                             : FB_O_RDWR | FB_O_CREAT | FB_O_EXCL;
    return open(path, flags | FB_O_CLOEXEC, mode);
}

static int stat_kind(const uint8_t *st, uint64_t *size) {
    uint16_t mode = *(const uint16_t *)(st + FB_ST_MODE);
    if (size) *size = *(const uint64_t *)(st + FB_ST_SIZE);
    switch (mode & FB_S_IFMT) {
    case FB_S_IFREG: return PAL_FILE;
    case FB_S_IFDIR: return PAL_DIR;
    default: return PAL_OTHER;
    }
}

int pal_stat(const char *path, int follow, uint64_t *size) {
    _Alignas(8) uint8_t st[FB_STAT_SIZE + 64];
    if ((follow ? stat(path, st) : lstat(path, st)) != 0) return PAL_NONE;
    return stat_kind(st, size);
}

int pal_fstat(int fd, uint64_t *size) {
    _Alignas(8) uint8_t st[FB_STAT_SIZE + 64];
    if (fstat(fd, st) != 0) return PAL_NONE;
    return stat_kind(st, size);
}

void *pal_dir_open(const char *path) { return opendir(path); }

const char *pal_dir_next(void *dir) {
    const char *e = readdir(dir);
    return e ? e + FB_D_NAME : NULL;
}

void pal_dir_close(void *dir) { closedir(dir); }

void pal_on_user_signal(void (*handler)(int)) {
    struct fb_sigaction sa = {(void (*)(int, void *, void *))handler, 0, {0}};
    sigaction(FB_SIGUSR1, &sa, NULL);
}

static void (*profile_report)(uint64_t pc, uint64_t top);

// The program's code, from the module list: system code reports the program's caller.
static uint64_t program_lo, program_hi;

// mc_rsp follows mc_rip, mc_cs and mc_rflags. In system code (libkernel, the C library) the
// first word on the stack that points into the program's code is taken for the return address
// of its call into the system; frames are not linked, so it is a guess that a stale word can
// mislead. Only the first 128 words are looked at, well inside any thread's stack.
static void on_profile(int sig, void *si, void *uc) {
    (void)sig, (void)si;
    uint64_t pc = *(uint64_t *)((char *)uc + FB_UC_RIP), top = 0;
    uint64_t *rsp = *(uint64_t **)((char *)uc + FB_UC_RIP + 24);
    if (rsp && pc >= 0x800000000ull) {
        for (int i = 0; i < 128 && !top; i++)
            if (rsp[i] >= program_lo && rsp[i] < program_hi) top = rsp[i];
    }
    profile_report(pc, top);
}

// Loaded modules, for symbolizing samples outside the payload: libkernel and the C library.
typedef struct {
    void *address;
    uint32_t size;
    int32_t prot;
} ModuleSegment;
typedef struct {
    size_t size;
    char name[256];
    ModuleSegment segments[4];
    uint32_t nsegments;
    uint8_t fingerprint[20];
} ModuleInfo;
int32_t sceKernelGetModuleList(int32_t *array, size_t size, size_t *available);
int32_t sceKernelGetModuleInfo(int32_t handle, ModuleInfo *info);

void pal_on_profile_signal(void (*report)(uint64_t pc, uint64_t top)) {
    profile_report = report;
    int32_t mods[64];
    size_t n = 0;
    if (sceKernelGetModuleList(mods, 64, &n) == 0) {
        for (size_t i = 0; i < n && i < 64; i++) {
            ModuleInfo m = {.size = sizeof m};
            if (sceKernelGetModuleInfo(mods[i], &m) != 0) continue;
            for (uint32_t k = 0; k < m.nsegments && k < 4; k++) {
                if (i == 0 && m.segments[k].prot == 5) {
                    program_lo = (uint64_t)m.segments[k].address;
                    program_hi = program_lo + m.segments[k].size;
                }
                char line[384];
                int len = snprintf(line, sizeof line, "[prof] module %s segment %u at %p size %#x prot %d\n", m.name,
                                   k, m.segments[k].address, m.segments[k].size, m.segments[k].prot);
                if (len > 0) write(2, line, (uint64_t)len < sizeof line ? (uint64_t)len : sizeof line - 1);
            }
        }
    }
    struct fb_sigaction sa = {on_profile, FB_SA_RESTART | FB_SA_SIGINFO, {0}};
    sigaction(FB_SIGPROF, &sa, NULL);
}

// The ELF loader binds the payload to libkernel and the C library only; there is nothing else to
// load libraries from. A build with FFmpeg (tools/ps4-ffmpeg.sh) has its VP9 decoder linked in:
// opening libavcodec or libavutil gives a table of the functions the runtime looks up in them.
#ifdef THESEUS_PS4_FFMPEG
// Declared without their types: only their addresses are taken.
void avcodec_find_decoder(void), avcodec_alloc_context3(void), avcodec_open2(void), av_packet_alloc(void),
    av_new_packet(void), av_packet_free(void), avcodec_send_packet(void), avcodec_receive_frame(void),
    av_frame_alloc(void), av_frame_free(void), av_log_set_level(void);

typedef struct {
    const char *name;
    void (*fn)(void);
} Linked;

static const Linked avcodec_fns[] = {
    {"avcodec_find_decoder", avcodec_find_decoder},
    {"avcodec_alloc_context3", avcodec_alloc_context3},
    {"avcodec_open2", avcodec_open2},
    {"av_packet_alloc", av_packet_alloc},
    {"av_new_packet", av_new_packet},
    {"av_packet_free", av_packet_free},
    {"avcodec_send_packet", avcodec_send_packet},
    {"avcodec_receive_frame", avcodec_receive_frame},
    {NULL, NULL},
};
static const Linked avutil_fns[] = {
    {"av_frame_alloc", av_frame_alloc},
    {"av_frame_free", av_frame_free},
    {"av_log_set_level", av_log_set_level},
    {NULL, NULL},
};

static int same(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

static int starts(const char *s, const char *prefix) {
    while (*prefix && *s == *prefix) s++, prefix++;
    return !*prefix;
}

void *pal_dlopen(const char *name) {
    if (starts(name, "libavcodec.so.")) return (void *)avcodec_fns;
    if (starts(name, "libavutil.so.")) return (void *)avutil_fns;
    return NULL;
}

void *pal_dlsym(void *lib, const char *symbol) {
    for (const Linked *l = lib; l && l->name; l++)
        if (same(l->name, symbol)) return (void *)l->fn;
    return NULL;
}
#else
void *pal_dlopen(const char *name) {
    (void)name;
    return NULL;
}

void *pal_dlsym(void *lib, const char *symbol) {
    (void)lib, (void)symbol;
    return NULL;
}
#endif

// The OpenOrbis headers are musl's, whose errno is this; the console's is libkernel's __error.
int *__errno_location(void) { return __error(); }

uint64_t pal_realtime_ns(void) {
    struct fb_timespec ts;
    clock_gettime(FB_CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static struct fb_timespec timespec_of(uint64_t ns) {
    return (struct fb_timespec){(int64_t)(ns / 1000000000u), (int64_t)(ns % 1000000000u)};
}

void pal_sleep_ns(uint64_t ns) { pal_sleep_until_ns(pal_now_ns() + ns); }

// No clock_nanosleep before FreeBSD 11: a relative sleep, again after a signal.
void pal_sleep_until_ns(uint64_t deadline_ns) {
    for (uint64_t now; (now = pal_now_ns()) < deadline_ns;) {
        struct fb_timespec ts = timespec_of(deadline_ns - now);
        nanosleep(&ts, NULL);
    }
}

// Rust's standard library is built for FreeBSD 12 or later (tools/ps4/x86_64-theseus-ps4.json) and
// calls these, which FreeBSD 9 lacks: clock_nanosleep for thread::sleep (relative, on the
// monotonic clock), pthread_setname_np for named threads (names are not kept).
int clock_nanosleep(int clock, int flags, const struct fb_timespec *t, struct fb_timespec *left) {
    (void)left;
    if (clock != FB_CLOCK_MONOTONIC || flags) return FB_EINVAL;
    pal_sleep_ns((uint64_t)t->tv_sec * 1000000000u + (uint64_t)t->tv_nsec);
    return 0;
}

int pthread_setname_np(void *thread, const char *name) {
    (void)thread, (void)name;
    return 0;
}

void pal_cond_init(void *cond) {
    void *a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, FB_CLOCK_MONOTONIC);
    pthread_cond_init(cond, &a);
    pthread_condattr_destroy(&a);
}

int pal_cond_wait_until(void *cond, void *mutex, uint64_t deadline_ns) {
    struct fb_timespec ts = timespec_of(deadline_ns);
    return pthread_cond_timedwait(cond, mutex, &ts) == FB_ETIMEDOUT;
}

int pal_wait(uint32_t *addr, uint32_t expected, int64_t timeout_ns) {
    if (__atomic_load_n(addr, __ATOMIC_SEQ_CST) != expected) return PAL_AGAIN;
    struct fb_timespec ts = {timeout_ns / 1000000000, timeout_ns % 1000000000};
    // A relative timeout in uaddr2 with uaddr 0, which FreeBSD 9 and later read the same way.
    if (_umtx_op(addr, FB_UMTX_OP_WAIT_UINT_PRIVATE, expected, NULL, timeout_ns >= 0 ? &ts : NULL) == 0)
        return PAL_WOKEN;
    switch (*__error()) {
    case FB_ETIMEDOUT:
        return PAL_TIMEDOUT;
    case FB_EINTR:
        return PAL_INTERRUPTED;
    default:
        return PAL_WOKEN;
    }
}

void pal_wake(uint32_t *addr, int32_t n) { _umtx_op(addr, FB_UMTX_OP_WAKE_PRIVATE, (unsigned long)n, NULL, NULL); }

static void (*fault_report)(uint64_t addr, uint64_t pc, int bus);

static void on_fault(int sig, void *si, void *uc) {
#ifdef THESEUS_PAL_ORBIS_APP
    if (sig == FB_SIGSEGV && dm_fault(*(uint64_t *)((char *)si + FB_SI_ADDR))) return;
#endif
    if (fault_report) fault_report(*(uint64_t *)((char *)si + FB_SI_ADDR), *(uint64_t *)((char *)uc + FB_UC_RIP), sig == FB_SIGBUS);
    struct fb_sigaction dfl = {0};
    sigaction(sig, &dfl, NULL);
    raise(sig);
}

void pal_on_fault(void (*report)(uint64_t addr, uint64_t pc, int bus)) {
    fault_report = report;
    struct fb_sigaction sa = {on_fault, FB_SA_SIGINFO | FB_SA_NODEFER, {0}};
    sigaction(FB_SIGSEGV, &sa, NULL);
    sigaction(FB_SIGBUS, &sa, NULL);
}

static int tls_key;

void *pal_tls(void) { return pthread_getspecific(tls_key); }
void pal_set_tls(void *p) { pthread_setspecific(tls_key, p); }

#ifndef THESEUS_PAL_ORBIS_APP
_Noreturn void pal_exit(int code) {
    // Only the program's output reaches whoever sent it, so the exit code goes there too, as a
    // last line starting with an ASCII record separator (tools/difftest.py reads it).
    char line[32];
    int n = snprintf(line, sizeof line, "\x1etheseus-exit %d\n", code);
    if (n > 0) write(2, line, (uint64_t)n);
    _exit(code);
}
#endif

// The C library's allocator, replaced: its heap in an ELF-loader process is about 3 MB. Defined
// here, these bind the runtime's own calls (C and Rust); the console's libraries keep theirs.
//
// Blocks up to 128 KiB come from power-of-two size classes carved from 1 MiB mappings, with freed
// blocks kept on a list per class; larger ones are mappings of their own. Every block starts with
// a 16-byte header; an over-aligned block points back to the block it was cut from.

enum { HEAP_CLASSES = 13, HEAP_MIN = 32, HEAP_CHUNK = 1 << 20, HEAP_LARGE = 0xff, HEAP_ALIGNED = 0xfe };

typedef struct {
    uint64_t size; // usable bytes; for HEAP_ALIGNED, the address of the outer block
    uint64_t kind; // size class, HEAP_LARGE or HEAP_ALIGNED
} HeapHdr;

static struct {
    int lock;
    void *free[HEAP_CLASSES];
    char *bump, *end;
} heap;

static void heap_lock(void) {
    while (__atomic_exchange_n(&heap.lock, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&heap.lock, __ATOMIC_RELAXED)) sched_yield();
}
static void heap_unlock(void) { __atomic_store_n(&heap.lock, 0, __ATOMIC_RELEASE); }

// Heap mappings have independent lifetimes. Allocate exact runs outside the guest
// page pool so even a large block can be returned to the system in one call.
// Direct offsets are page aligned. Bias by one page so physical address zero
// is distinct from flexible memory and the low byte still holds the block kind.
#ifdef THESEUS_PAL_ORBIS_APP
static void heap_release(int64_t phys, uint64_t len) {
    if (sceKernelReleaseDirectMemory(phys, len)) {
        static const char msg[] = "theseus: cannot release direct heap memory\n";
        write(2, msg, sizeof msg - 1);
        pal_exit(70);
    }
}
#endif

static void *heap_map(uint64_t len, uint64_t *offset) {
#ifdef THESEUS_PAL_ORBIS_APP
    int64_t phys;
    if (!sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), len, DM_PAGE, DM_WB_ONION, &phys)) {
        void *at = NULL;
        if (!sceKernelMapDirectMemory(&at, len, DM_PROT_CPU_RW, 0, phys, DM_PAGE)) {
            if (offset) *offset = (uint64_t)phys + DM_PAGE;
            return at;
        }
        heap_release(phys, len);
    }
#endif
    if (offset) *offset = 0;
    void *p = mmap(NULL, len, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
    return p == (void *)-1 ? NULL : p;
}

void *malloc(uint64_t n) {
    uint64_t need = n + sizeof(HeapHdr);
    if (need < n) return NULL;
    HeapHdr *h;
    if (need > (uint64_t)HEAP_MIN << (HEAP_CLASSES - 1)) {
        uint64_t page = pal_page_size(), len = (need + page - 1) & ~(page - 1);
        if (len < need) return NULL;
        uint64_t offset;
        h = heap_map(len, &offset);
        if (!h) return NULL;
        *h = (HeapHdr){len - sizeof(HeapHdr), offset | HEAP_LARGE};
        return h + 1;
    }
    unsigned c = 0;
    while ((uint64_t)HEAP_MIN << c < need) c++;
    uint64_t size = (uint64_t)HEAP_MIN << c;
    heap_lock();
    if ((h = heap.free[c])) {
        heap.free[c] = *(void **)h;
    } else {
        if ((uint64_t)(heap.end - heap.bump) < size) { // the rest of the old chunk is dropped
            char *p = heap_map(HEAP_CHUNK, NULL);
            if (!p) {
                heap_unlock();
                return NULL;
            }
            heap.bump = p, heap.end = p + HEAP_CHUNK;
        }
        h = (HeapHdr *)heap.bump;
        heap.bump += size;
    }
    heap_unlock();
    *h = (HeapHdr){size - sizeof(HeapHdr), c};
    return h + 1;
}

static HeapHdr *heap_outer(void *p) {
    HeapHdr *h = (HeapHdr *)p - 1;
    return h->kind == HEAP_ALIGNED ? (HeapHdr *)h->size : h;
}

void free(void *p) {
    if (!p) return;
    HeapHdr *h = heap_outer(p);
    if ((h->kind & 0xff) == HEAP_LARGE) {
        uint64_t len = h->size + sizeof(HeapHdr);
#ifdef THESEUS_PAL_ORBIS_APP
        uint64_t offset = h->kind & ~0xffull;
        if (offset) {
            if (munmap(h, len)) {
                static const char msg[] = "theseus: cannot unmap direct heap memory\n";
                write(2, msg, sizeof msg - 1);
                pal_exit(70);
            }
            heap_release((int64_t)(offset - DM_PAGE), len);
            return;
        }
#endif
        munmap(h, len);
        return;
    }
    heap_lock();
    *(void **)h = heap.free[h->kind];
    heap.free[h->kind] = h;
    heap_unlock();
}

void *calloc(uint64_t count, uint64_t n) {
    uint64_t total;
    if (__builtin_mul_overflow(count, n, &total)) return NULL;
    void *p = malloc(total);
    if (p) memset(p, 0, total);
    return p;
}

// Usable bytes from p to the end of its block.
static uint64_t heap_usable(void *p) {
    HeapHdr *h = heap_outer(p);
    return (uint64_t)((char *)(h + 1) + h->size - (char *)p);
}

void *realloc(void *p, uint64_t n) {
    if (!p) return malloc(n);
    uint64_t have = heap_usable(p);
    if (n <= have) return p;
    void *q = malloc(n);
    if (q) {
        memcpy(q, p, have);
        free(p);
    }
    return q;
}

void *memalign(uint64_t align, uint64_t n) {
    if (align <= 16) return malloc(n);
    if (align & (align - 1)) return NULL;
    uint64_t need = n + align + sizeof(HeapHdr);
    if (need < n) return NULL;
    char *outer = malloc(need);
    if (!outer) return NULL;
    uint64_t at = ((uint64_t)outer + sizeof(HeapHdr) + align - 1) & ~(align - 1);
    ((HeapHdr *)at)[-1] = (HeapHdr){(uint64_t)((HeapHdr *)outer - 1), HEAP_ALIGNED};
    return (void *)at;
}

int posix_memalign(void **out, uint64_t align, uint64_t n) {
    if (align < sizeof(void *) || (align & (align - 1))) return 22; // EINVAL
    void *p = memalign(align, n);
    if (!p) return 12; // ENOMEM
    *out = p;
    return 0;
}

void *aligned_alloc(uint64_t align, uint64_t n) { return memalign(align, n); }

// C library functions the Rust standard library imports and the console's libraries lack.

int sysctl(const int *name, unsigned namelen, void *old, uint64_t *oldlen, const void *new_, uint64_t newlen);

// Hash map keys: kern.arandom, at most 256 bytes a call.
void arc4random_buf(void *buf, uint64_t n) {
    static const int mib[2] = {1 /* CTL_KERN */, 37 /* KERN_ARND */};
    for (uint64_t done = 0; done < n;) {
        uint64_t len = n - done < 256 ? n - done : 256;
        if (sysctl(mib, 2, (char *)buf + done, &len, NULL, 0) || !len) {
            static const char msg[] = "theseus: kern.arandom failed\n";
            write(2, msg, sizeof msg - 1);
            pal_exit(70);
        }
        done += len;
    }
}

// Backtraces: no loaded objects are listed, so a panic's backtrace has no symbols.
int dl_iterate_phdr(int (*callback)(void *info, uint64_t size, void *data), void *data) {
    (void)callback, (void)data;
    return 0;
}

int main(int argc, char **argv);

#ifdef THESEUS_PAL_ORBIS_APP
#ifndef THESEUS_LOG_PORT
#define THESEUS_LOG_PORT 9026 // tools/ps4-pkg.py connects here
#endif

int sceNetSocket(const char *name, int family, int type, int protocol);
int sceNetSetsockopt(int s, int level, int name, const void *value, uint32_t len);
int sceNetBind(int s, const void *addr, uint32_t len);
int sceNetListen(int s, int backlog);
int sceNetAccept(int s, void *addr, uint32_t *len);
int sceNetSocketClose(int s);
int sceSystemServiceLoadExec(const char *path, char *const *argv);
fb_ssize_t _write(int fd, const void *buf, uint64_t n);
int sceKernelUsleep(uint32_t us);

// An application cannot exit(): the system call is refused (SIGSYS). It asks the system to end it.
static _Noreturn void app_exit(void) {
    sceSystemServiceLoadExec("exit", NULL);
    for (;;) sceKernelUsleep(1000000);
}

// The application's output: the first connection to THESEUS_LOG_PORT. Its stdout and stderr are
// devices that cannot be replaced (dup2 is refused), so the runtime's writes to them (C and Rust
// alike write through write(2)) go to the connection instead; the C library's own do not.
static int log_fd = -1;

fb_ssize_t write(int fd, const void *buf, uint64_t n) { return _write((fd == 1 || fd == 2) && log_fd >= 0 ? log_fd : fd, buf, n); }

_Noreturn void pal_exit(int code) {
    char line[32];
    int n = snprintf(line, sizeof line, "\x1etheseus-exit %d\n", code);
    if (n > 0) write(2, line, (uint64_t)n);
    if (log_fd >= 0) sceNetSocketClose(log_fd);
    app_exit();
}

static void log_connection(void) {
    char line[96];
    int one = 1, s = sceNetSocket("theseus log", 2, 1, 0);
    struct {
        uint8_t len, family;
        uint16_t port; // big-endian
        uint32_t addr;
        uint8_t zero[8];
    } sa = {16, 2, (uint16_t)(THESEUS_LOG_PORT >> 8 | (THESEUS_LOG_PORT & 0xff) << 8), 0, {0}};
    int r = s < 0 ? s : sceNetSetsockopt(s, 0xffff, 4, &one, sizeof one); // SOL_SOCKET, SO_REUSEADDR
    if (!r) r = sceNetBind(s, &sa, sizeof sa);
    if (!r) r = sceNetListen(s, 1);
    int c = r ? r : sceNetAccept(s, NULL, NULL);
    if (c < 0) {
        snprintf(line, sizeof line, "theseus: no log connection on port %d (%#x)\n", THESEUS_LOG_PORT, c);
        sceKernelDebugOutText(0, line);
        app_exit();
    }
    log_fd = c;
}

// Called by OpenOrbis's crt1 (_start) with the application's arguments.
_Noreturn void __libc_start_main(int (*main_)(int, char **), int argc, char **argv) {
    (void)argc, (void)argv;
    log_connection();
    pthread_key_create(&tls_key, NULL);
    pal_exit(main_(0, NULL));
}
#else
__attribute__((force_align_arg_pointer)) _Noreturn void _start(void) {
    pthread_key_create(&tls_key, NULL);
    pal_exit(main(0, NULL));
}
#endif

// Lifted code calls fmaf for each guest fused multiply-add: the CPU has no FMA instruction. This
// one is in the program, not across a module boundary in libSceLibcInternal (fmaf.h).
#include "fmaf.h"
float fmaf(float x, float y, float z) { return theseus_fmaf(x, y, z); }
