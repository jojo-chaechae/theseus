// PAL for the PS4 (Orbis OS, based on FreeBSD 9), as a payload of the console's ELF loader.
//
// The program links against the console's own libkernel and C library (libSceLibcInternal); the
// ELF loader binds their symbols by name when it loads the program. The headers the ps4 target
// compiles with are OpenOrbis's musl ones, whose constants and structures are Linux's, so this file
// includes none of the OS headers and declares the FreeBSD calls and values it uses itself.
//
// The loader runs no initializers and sets up no ELF TLS; it calls the entry point (_start below)
// with the process's stdout and stderr on the TCP connection the program came in on.
#include "theseus/pal.h"

#include <stdint.h>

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
    FB_SIGUSR1 = 30,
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

// siginfo_t.si_addr, and the saved rip in ucontext_t (uc_sigmask, then mcontext_t with mc_rip
// after the 15 general registers, mc_onstack, and the trapno, addr, flags and err words).
enum { FB_SI_ADDR = 24, FB_UC_RIP = 16 + 20 * 8 };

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
_Noreturn void _exit(int code);
// libSceLibcInternal
int snprintf(char *s, uint64_t n, const char *fmt, ...);
void *opendir(const char *path);
void *readdir(void *dir);
int closedir(void *dir);

size_t pal_page_size(void) {
    static size_t page;
    if (!page) page = (size_t)getpagesize();
    return page;
}

size_t pal_thread_stack_size(void) { return 8u << 20; }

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

void pal_unmap(uint64_t addr, uint64_t size) { munmap((void *)addr, size); }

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

uint64_t pal_now_ns(void) {
    struct fb_timespec ts;
    clock_gettime(FB_CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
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

// The ELF loader binds the payload to libkernel and the C library only; there is nothing else to
// load codecs from.
void *pal_dlopen(const char *name) {
    (void)name;
    return NULL;
}

void *pal_dlsym(void *lib, const char *symbol) {
    (void)lib, (void)symbol;
    return NULL;
}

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
    fault_report(*(uint64_t *)((char *)si + FB_SI_ADDR), *(uint64_t *)((char *)uc + FB_UC_RIP), sig == FB_SIGBUS);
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

_Noreturn void pal_exit(int code) {
    // Only the program's output reaches whoever sent it, so the exit code goes there too, as a
    // last line starting with an ASCII record separator (tools/difftest.py reads it).
    char line[32];
    int n = snprintf(line, sizeof line, "\x1etheseus-exit %d\n", code);
    if (n > 0) write(2, line, (uint64_t)n);
    _exit(code);
}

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

int sched_yield(void);
void *memset(void *s, int c, uint64_t n);
void *memcpy(void *d, const void *s, uint64_t n);

static void heap_lock(void) {
    while (__atomic_exchange_n(&heap.lock, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&heap.lock, __ATOMIC_RELAXED)) sched_yield();
}
static void heap_unlock(void) { __atomic_store_n(&heap.lock, 0, __ATOMIC_RELEASE); }

void *malloc(uint64_t n) {
    uint64_t need = n + sizeof(HeapHdr);
    if (need < n) return NULL;
    HeapHdr *h;
    if (need > (uint64_t)HEAP_MIN << (HEAP_CLASSES - 1)) {
        uint64_t page = pal_page_size(), len = (need + page - 1) & ~(page - 1);
        if (len < need) return NULL;
        h = mmap(NULL, len, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
        if (h == (void *)-1) return NULL;
        *h = (HeapHdr){len - sizeof(HeapHdr), HEAP_LARGE};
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
            char *p = mmap(NULL, HEAP_CHUNK, FB_PROT_READ | FB_PROT_WRITE, FB_MAP_PRIVATE | FB_MAP_ANON, -1, 0);
            if (p == (void *)-1) {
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
    if (h->kind == HEAP_LARGE) {
        munmap(h, h->size + sizeof(HeapHdr));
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

__attribute__((force_align_arg_pointer)) _Noreturn void _start(void) {
    pthread_key_create(&tls_key, NULL);
    pal_exit(main(0, NULL));
}
