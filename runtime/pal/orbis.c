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
    FB_MAP_PRIVATE = 2,
    FB_MAP_ANON = 0x1000,
    FB_O_RDONLY = 0,
    FB_SEEK_END = 2,
    FB_EEXIST = 17,
    FB_EINTR = 4,
    FB_ETIMEDOUT = 60,
    FB_CLOCK_MONOTONIC = 4,
    FB_SIGBUS = 10,
    FB_SIGSEGV = 11,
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

// libkernel
void *mmap(void *addr, uint64_t len, int prot, int flags, int fd, int64_t off);
int munmap(void *addr, uint64_t len);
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
fb_ssize_t write(int fd, const void *buf, uint64_t n);
_Noreturn void _exit(int code);
// libSceLibcInternal
int snprintf(char *s, uint64_t n, const char *fmt, ...);

size_t pal_page_size(void) {
    static size_t page;
    if (!page) page = (size_t)getpagesize();
    return page;
}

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
