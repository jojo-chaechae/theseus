// PAL for POSIX hosts. Linux only so far; macOS and Android add their cases here.
#define _GNU_SOURCE
#include "theseus/pal.h"

#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <ucontext.h>
#else
#error "PAL posix: only Linux is implemented"
#endif

__thread void *pal_tls_value;

size_t pal_page_size(void) {
    static size_t page;
    if (!page) page = (size_t)sysconf(_SC_PAGESIZE);
    return page;
}

int pal_map_fixed(uint64_t addr, uint64_t size) {
    void *p = mmap((void *)addr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return errno;
    if ((uint64_t)p != addr) { // a kernel before 4.17 takes the flag as a hint
        munmap(p, size);
        return EEXIST;
    }
    return 0;
}

int pal_wait(uint32_t *addr, uint32_t expected, int64_t timeout_ns) {
    struct timespec ts, *t = NULL;
    if (timeout_ns >= 0) {
        ts.tv_sec = timeout_ns / 1000000000, ts.tv_nsec = timeout_ns % 1000000000;
        t = &ts;
    }
    if (syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, expected, t, NULL, 0) == 0) return 0;
    return errno;
}

void pal_wake(uint32_t *addr, int32_t n) { syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, n, NULL, NULL, 0); }

uint64_t pal_fault_pc(const void *uc) {
#if defined(__x86_64__)
    return (uint64_t)((const ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    return (uint64_t)((const ucontext_t *)uc)->uc_mcontext.pc;
#endif
}
