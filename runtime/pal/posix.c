// PAL for POSIX hosts: Linux, and Android (bionic). macOS adds its case here.
#define _GNU_SOURCE
#include "theseus/pal.h"

#include <errno.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <ucontext.h>
#else
#error "PAL posix: only Linux and Android are implemented"
#endif

#if defined(__ANDROID__)
// Android's static libc (the android-arm64 target links statically) has no dlopen or dlsym; they
// are then NULL, which pal_dlopen reports as a library the host cannot load.
#pragma weak dlopen
#pragma weak dlsym
#endif

__thread void *pal_tls_value;

size_t pal_page_size(void) {
    static size_t page;
    if (!page) page = (size_t)sysconf(_SC_PAGESIZE);
    return page;
}

size_t pal_thread_stack_size(void) { return 64u << 20; }

int pal_map_fixed(uint64_t addr, uint64_t size) {
    void *p = mmap((void *)addr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return errno;
    if ((uint64_t)p != addr) { // a kernel before 4.17 takes the flag as a hint
        munmap(p, size);
        return EEXIST;
    }
    return 0;
}

void *pal_map(size_t size) {
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

uint64_t pal_maps_generation;

void pal_unmap(uint64_t addr, uint64_t size) {
    __atomic_fetch_add(&pal_maps_generation, 1, __ATOMIC_RELAXED);
    munmap((void *)addr, size);
}

void pal_prefault(const void *addr, uint64_t size) { (void)addr, (void)size; }

int pal_shm_new(uint64_t size) {
    int fd = memfd_create("theseus-shared", MFD_CLOEXEC);
    if (fd < 0) return -1;
    if (ftruncate(fd, (off_t)size) != 0) {
        int e = errno;
        close(fd);
        errno = e;
        return -1;
    }
    return fd;
}

int pal_map_shared(int shm, uint64_t size, uint64_t *addr) {
    uint64_t want = *addr;
    void *p = mmap((void *)want, size, PROT_READ | PROT_WRITE, MAP_SHARED | (want ? MAP_FIXED_NOREPLACE : 0), shm, 0);
    if (p == MAP_FAILED) return errno;
    if (want && (uint64_t)p != want) {
        munmap(p, size);
        return EEXIST;
    }
    *addr = (uint64_t)p;
    return 0;
}

int pal_map_file(const char *path, const uint8_t **data, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return errno;
    struct stat st;
    if (fstat(fd, &st)) {
        int e = errno;
        close(fd);
        return e;
    }
    void *p = st.st_size ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : (void *)"";
    int e = errno;
    close(fd);
    if (p == MAP_FAILED) return e;
    *data = p, *size = (size_t)st.st_size;
    return 0;
}

uint64_t pal_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

int pal_errno(void) { return errno; }

int pal_open(const char *path, int how, int mode) {
    int flags = how == PAL_OPEN_READ ? O_RDONLY : how == PAL_OPEN_READ_WRITE ? O_RDWR : O_RDWR | O_CREAT | O_EXCL;
    return open(path, flags | O_CLOEXEC, mode);
}

static int kind_of(mode_t m) { return S_ISREG(m) ? PAL_FILE : S_ISDIR(m) ? PAL_DIR : PAL_OTHER; }

int pal_stat(const char *path, int follow, uint64_t *size) {
    struct stat st;
    if ((follow ? stat(path, &st) : lstat(path, &st)) != 0) return PAL_NONE;
    if (size) *size = (uint64_t)st.st_size;
    return kind_of(st.st_mode);
}

int pal_fstat(int fd, uint64_t *size) {
    struct stat st;
    if (fstat(fd, &st) != 0) return PAL_NONE;
    if (size) *size = (uint64_t)st.st_size;
    return kind_of(st.st_mode);
}

void *pal_dir_open(const char *path) { return opendir(path); }

const char *pal_dir_next(void *dir) {
    struct dirent *e = readdir(dir);
    return e ? e->d_name : NULL;
}

void pal_dir_close(void *dir) { closedir(dir); }

void pal_on_user_signal(void (*handler)(int)) { signal(SIGUSR1, handler); }

void *pal_dlopen(const char *name) {
#if defined(__ANDROID__)
    if (!dlopen) return NULL;
#endif
    return dlopen(name, RTLD_NOW | RTLD_GLOBAL);
}

void *pal_dlsym(void *lib, const char *symbol) {
#if defined(__ANDROID__)
    if (!dlsym) return NULL;
#endif
    return dlsym(lib, symbol);
}

uint64_t pal_realtime_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static struct timespec timespec_of(uint64_t ns) {
    return (struct timespec){(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
}

void pal_sleep_ns(uint64_t ns) { pal_sleep_until_ns(pal_now_ns() + ns); }

void pal_sleep_until_ns(uint64_t deadline_ns) {
    struct timespec ts = timespec_of(deadline_ns);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {}
}

void pal_cond_init(void *cond) {
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(cond, &a);
    pthread_condattr_destroy(&a);
}

int pal_cond_wait_until(void *cond, void *mutex, uint64_t deadline_ns) {
    struct timespec ts = timespec_of(deadline_ns);
    return pthread_cond_timedwait(cond, mutex, &ts) == ETIMEDOUT;
}

int pal_wait(uint32_t *addr, uint32_t expected, int64_t timeout_ns) {
    struct timespec ts, *t = NULL;
    if (timeout_ns >= 0) {
        ts.tv_sec = timeout_ns / 1000000000, ts.tv_nsec = timeout_ns % 1000000000;
        t = &ts;
    }
    if (syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, expected, t, NULL, 0) == 0) return PAL_WOKEN;
    switch (errno) {
    case EAGAIN:
        return PAL_AGAIN;
    case ETIMEDOUT:
        return PAL_TIMEDOUT;
    default:
        return PAL_INTERRUPTED;
    }
}

void pal_wake(uint32_t *addr, int32_t n) { syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, n, NULL, NULL, 0); }

#if defined(__ANDROID__)
// Defined by the APK's app shell (android_activity.c) and absent from the static executable: it
// drains the program's output before the process ends.
extern void theseus_android_exit(int code) __attribute__((weak));
#endif

_Noreturn void pal_exit(int code) {
#if defined(__ANDROID__)
    if (theseus_android_exit) theseus_android_exit(code);
#endif
    _exit(code);
}

static void (*fault_report)(uint64_t addr, uint64_t pc, int bus);

static void on_fault(int sig, siginfo_t *si, void *uc) {
    uint64_t pc = 0;
#if defined(__x86_64__)
    pc = (uint64_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    pc = (uint64_t)((ucontext_t *)uc)->uc_mcontext.pc;
#endif
    fault_report((uint64_t)(uintptr_t)si->si_addr, pc, sig == SIGBUS);
    signal(sig, SIG_DFL);
    raise(sig);
}

void pal_on_fault(void (*report)(uint64_t addr, uint64_t pc, int bus)) {
    fault_report = report;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}
