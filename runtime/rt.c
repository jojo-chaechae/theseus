// Core runtime: guest image mapping, function lookup, traps, and the process entry.
#define _GNU_SOURCE
#include <xmmintrin.h>
#include "theseus/rt.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint64_t addr;
    ThGuestFn fn;
} ThFnEntry;

// Emitted by the builder into the lifted module.
extern const ThFnEntry theseus_fn_table[];
extern const uint64_t theseus_fn_count;
extern const uint64_t theseus_entry;
extern const char theseus_image_path[];
extern const uint32_t theseus_abi_version;
extern const char theseus_miss_log[];

_Noreturn void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("theseus: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    _exit(70);
}

// Indirect calls (virtual calls, returns through function pointers) land here
// constantly; a binary search over every lifted function costs a dozen cache
// misses, so each thread keeps a direct-mapped cache in front of it.
#define LOOKUP_CACHE 4096
typedef struct {
    uint64_t addr;
    ThGuestFn fn;
} LookupSlot;
static __thread LookupSlot lookup_cache[LOOKUP_CACHE];

// Native functions standing in for guest functions (rt_replace): an open-addressed table that
// only grows. A slot's address is claimed first and its function stored after, so a reader can
// see a claimed slot without a function yet and takes the guest's code that time.
#define REPLACED 4096
static struct {
    _Atomic uint64_t addr;
    _Atomic(ThGuestFn) fn;
} replaced[REPLACED];
static _Atomic uint32_t replaced_count;
// Bumped by every rt_replace; a thread whose cache is older empties it.
static _Atomic uint32_t replaced_gen;
static __thread uint32_t lookup_gen;

void rt_replace(uint64_t addr, ThGuestFn fn) {
    if (!addr) rt_fatal("rt_replace: address 0");
    for (uint64_t i = addr >> 2;; i++) {
        uint64_t want = 0;
        if (atomic_compare_exchange_strong(&replaced[i % REPLACED].addr, &want, addr)) {
            if (atomic_fetch_add(&replaced_count, 1) >= REPLACED / 2) rt_fatal("rt_replace: table full");
        } else if (want != addr) {
            continue;
        }
        atomic_store_explicit(&replaced[i % REPLACED].fn, fn, memory_order_release);
        atomic_fetch_add_explicit(&replaced_gen, 1, memory_order_release);
        return;
    }
}

static ThGuestFn replacement(uint64_t addr) {
    for (uint64_t i = addr >> 2;; i++) {
        uint64_t a = atomic_load_explicit(&replaced[i % REPLACED].addr, memory_order_acquire);
        if (a == addr) return atomic_load_explicit(&replaced[i % REPLACED].fn, memory_order_acquire);
        if (!a) return NULL;
    }
}

ThGuestFn rt_lookup_guest(ThCtx *c, uint64_t addr) {
    size_t lo = 0, hi = theseus_fn_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uint64_t a = theseus_fn_table[mid].addr;
        if (a == addr) return theseus_fn_table[mid].fn;
        if (a < addr) lo = mid + 1;
        else hi = mid;
    }
    // Code the build did not find: interpret it (and log it for the next build).
    c->pc = addr;
    return rt_interp_enter;
}

ThGuestFn rt_lookup(ThCtx *c, uint64_t addr) {
    uint32_t gen = atomic_load_explicit(&replaced_gen, memory_order_acquire);
    if (__builtin_expect(gen != lookup_gen, 0)) {
        memset(lookup_cache, 0, sizeof lookup_cache);
        lookup_gen = gen;
    }
    LookupSlot *slot = &lookup_cache[(addr >> 2) & (LOOKUP_CACHE - 1)];
    if (slot->addr == addr && slot->fn) return slot->fn;
    ThGuestFn fn = atomic_load_explicit(&replaced_count, memory_order_relaxed) ? replacement(addr) : NULL;
    if (!fn) fn = rt_lookup_guest(c, addr);
    if (fn == rt_interp_enter) return fn;
    slot->addr = addr;
    slot->fn = fn;
    return fn;
}

void rt_svc(ThCtx *c, uint32_t imm, uint64_t pc) {
    c->pc = pc;
    plat_svc(c, imm);
}

uint64_t rt_sysread(ThCtx *c, uint32_t reg) {
    uint64_t v;
    if (plat_sysread(c, reg, &v)) return v;
    switch (reg) {
    case TH_SYS_TPIDR_EL0:
        return c->tpidr;
    case TH_SYS_TPIDRRO_EL0:
        return c->tpidrro;
    case TH_SYS_FPCR:
        return c->fpcr;
    case TH_SYS_FPSR:
        return c->fpsr;
    case TH_SYS_CNTFRQ_EL0:
        return 19200000;
    case TH_SYS_CNTPCT_EL0:
    case TH_SYS_CNTVCT_EL0: {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (uint64_t)ts.tv_sec * 19200000ull + (uint64_t)ts.tv_nsec * 192ull / 10000ull;
    }
    case TH_SYS_CTR_EL0:
        return 0x8444c004; // 64-byte lines, as common Cortex cores report
    case TH_SYS_DCZID_EL0:
        return 0x10; // DC ZVA prohibited
    }
    rt_fatal("read of unsupported system register %#x", reg);
}

void rt_syswrite(ThCtx *c, uint32_t reg, uint64_t v) {
    if (plat_syswrite(c, reg, v)) return;
    switch (reg) {
    case TH_SYS_TPIDR_EL0:
        c->tpidr = v;
        return;
    case TH_SYS_FPCR:
        // Lifted code computes in the GIR FP mode: round to nearest even, no traps. DN only
        // changes NaN payloads, which GIR leaves unspecified; FZ16 only matters to binary16
        // arithmetic, which the front end does not lift. FZ (flush subnormal inputs and results to
        // zero, single and double) is the host's FTZ and DAZ, set per thread as the FPCR is.
        if (v & ~(uint64_t)((1u << 25) | (1u << 24) | (1u << 19)))
            rt_fatal("FPCR %#llx asks for a floating-point mode Theseus does not support "
                     "(rounding mode, alternative half precision or traps)",
                     (unsigned long long)v);
        _mm_setcsr((_mm_getcsr() & ~0x8040u) | ((v >> 24 & 1) ? 0x8040u : 0u));
        c->fpcr = (uint32_t)v;
        return;
    case TH_SYS_FPSR:
        c->fpsr = (uint32_t)v;
        return;
    }
    rt_fatal("write of unsupported system register %#x", reg);
}

void rt_cas16(void *p, uint64_t *expected, const uint64_t *desired) {
    unsigned __int128 e = (unsigned __int128)expected[1] << 64 | expected[0];
    unsigned __int128 d = (unsigned __int128)desired[1] << 64 | desired[0];
    __atomic_compare_exchange_n((unsigned __int128 *)p, &e, d, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    expected[0] = (uint64_t)e, expected[1] = (uint64_t)(e >> 64);
}

_Noreturn void rt_trap(ThCtx *c, uint64_t pc, const char *why) {
    c->pc = pc;
    rt_fatal("guest trap at %#llx: %s", (unsigned long long)pc, why);
}

// ---- threads -----------------------------------------------------------------------------

typedef struct {
    ThCtx ctx;
    void *data;
    jmp_buf exit;
} ThThread;

static __thread ThThread *th_self;

static void *thread_main(void *arg) {
    ThThread *t = arg;
    th_self = t;
    if (setjmp(t->exit) == 0) {
        // A return the host stack has no frame for (the guest returned or jumped above its
        // entry) lands here with pc saying where to go on; 0 is the entry's own return.
        uint64_t entry = t->ctx.pc, pc = entry;
        for (;;) {
            rt_lookup(&t->ctx, pc)(&t->ctx);
            if (!(pc = t->ctx.pc))
                rt_fatal("guest thread started at %#llx returned from its entry", (unsigned long long)entry);
        }
    }
    free(t);
    return NULL;
}

void rt_thread_spawn(const ThCtx *init, void *data) {
    ThThread *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("out of memory starting a guest thread");
    t->ctx = *init;
    t->ctx.excl_addr = ~0ull;
    t->data = data;
    pthread_attr_t a;
    pthread_attr_init(&a);
    // Guest calls are host calls, so guest recursion runs on this stack.
    pthread_attr_setstacksize(&a, 64u << 20);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    int e = pthread_create(&th, &a, thread_main, t);
    pthread_attr_destroy(&a);
    if (e) rt_fatal("cannot start a host thread: %s", strerror(e));
}

void *rt_thread_data(void) { return th_self ? th_self->data : NULL; }

_Noreturn void rt_thread_exit(void) {
    if (!th_self) rt_fatal("rt_thread_exit on the main guest thread");
    // Skips the lifted and interpreted frames of this thread; none of them own anything that
    // must be released except the interpreter's (see docs/dev/debt.md).
    longjmp(th_self->exit, 1);
}

// ---- guest image -------------------------------------------------------------------------
// Guest addresses are host addresses: every PT_LOAD segment is mapped at its own vaddr.

static void rd(const uint8_t *b, size_t len, size_t off, void *out, size_t n) {
    if (off + n > len || off + n < off) rt_fatal("image: truncated ELF");
    memcpy(out, b + off, n);
}

static void map_range(uint64_t start, uint64_t end) {
    void *p = mmap((void *)start, end - start, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || (uint64_t)p != start)
        rt_fatal("image: cannot map guest range %#llx-%#llx: %s", (unsigned long long)start,
                 (unsigned long long)end, strerror(errno));
}

static struct {
    uint64_t vaddr, memsz;
    uint32_t flags;
} segs[64];
static int nsegs;

int rt_image_segment(int i, uint64_t *vaddr, uint64_t *memsz, uint32_t *flags) {
    if (i < 0 || i >= nsegs) return 0;
    *vaddr = segs[i].vaddr, *memsz = segs[i].memsz, *flags = segs[i].flags;
    return 1;
}

static void load_image(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) rt_fatal("image %s: %s", path, strerror(errno));
    struct stat st;
    fstat(fd, &st);
    size_t len = (size_t)st.st_size;
    uint8_t *b = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (b == MAP_FAILED) rt_fatal("image %s: %s", path, strerror(errno));
    if (len < 64 || memcmp(b, "\x7f" "ELF", 4) != 0) rt_fatal("image %s: not an ELF file", path);

    uint64_t phoff;
    uint16_t phentsize, phnum;
    rd(b, len, 0x20, &phoff, 8);
    rd(b, len, 0x36, &phentsize, 2);
    rd(b, len, 0x38, &phnum, 2);
    uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);

    // Page ranges of all segments, merged, then mapped once each.
    uint64_t rs[64][2];
    int nr = 0;
    for (int i = 0; i < phnum; i++) {
        size_t p = phoff + (size_t)i * phentsize;
        uint32_t type;
        uint64_t vaddr, memsz;
        rd(b, len, p, &type, 4);
        if (type != 1) continue;
        rd(b, len, p + 16, &vaddr, 8);
        rd(b, len, p + 40, &memsz, 8);
        if (nr == 64) rt_fatal("image: too many segments");
        uint32_t flags;
        rd(b, len, p + 4, &flags, 4);
        segs[nsegs].vaddr = vaddr, segs[nsegs].memsz = memsz, segs[nsegs].flags = flags;
        nsegs++;
        rs[nr][0] = vaddr & ~(page - 1);
        rs[nr][1] = (vaddr + memsz + page - 1) & ~(page - 1);
        nr++;
    }
    for (int i = 0; i < nr; i++)
        for (int j = i + 1; j < nr; j++)
            if (rs[j][0] < rs[i][0]) {
                uint64_t t0 = rs[i][0], t1 = rs[i][1];
                rs[i][0] = rs[j][0], rs[i][1] = rs[j][1];
                rs[j][0] = t0, rs[j][1] = t1;
            }
    for (int i = 0; i < nr;) {
        uint64_t s = rs[i][0], e = rs[i][1];
        int j = i + 1;
        while (j < nr && rs[j][0] <= e) {
            if (rs[j][1] > e) e = rs[j][1];
            j++;
        }
        map_range(s, e);
        i = j;
    }
    for (int i = 0; i < phnum; i++) {
        size_t p = phoff + (size_t)i * phentsize;
        uint32_t type;
        uint64_t off, vaddr, filesz;
        rd(b, len, p, &type, 4);
        if (type != 1) continue;
        rd(b, len, p + 8, &off, 8);
        rd(b, len, p + 16, &vaddr, 8);
        rd(b, len, p + 32, &filesz, 8);
        if (off + filesz > len) rt_fatal("image: segment past the end of the file");
        memcpy((void *)vaddr, b + off, filesz);
    }
    munmap(b, len);
}

// A memory fault stops the program naming the address and, when the thread was interpreting,
// the guest function; the default action then runs (a core dump, under a debugger a stop).
// Generated by the builder: name, default, allowed values ('|'-separated), ...; NULL ends it.
extern const char *const theseus_game_settings[];

const char *th_game_setting(const char *name) {
    for (const char *const *s = theseus_game_settings; *s; s += 3) {
        if (strcmp(s[0], name)) continue;
        char env[64] = "THESEUS_SET_";
        size_t n = strlen(env);
        for (const char *p = name; *p && n + 1 < sizeof env; p++) env[n++] = (char)(*p >= 'a' && *p <= 'z' ? *p - 32 : *p);
        env[n] = 0;
        const char *v = getenv(env);
        if (!v) return s[1];
        size_t len = strlen(v);
        for (const char *a = s[2]; *a;) {
            const char *end = strchr(a, '|');
            size_t alen = end ? (size_t)(end - a) : strlen(a);
            if (alen == len && !memcmp(a, v, len)) return v;
            if (!end) break;
            a = end + 1;
        }
        rt_fatal("%s=%s: the game pack allows %s", env, v, s[2]);
    }
    rt_fatal("the game pack has no setting %s", name);
}

static void on_fault(int sig, siginfo_t *si, void *uc) {
    char msg[256];
    unsigned long long host_pc = 0;
#if defined(__linux__) && defined(__x86_64__)
    host_pc = (unsigned long long)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
#else
    (void)uc;
#endif
    uint64_t fn = rt_interp_current();
    int n = snprintf(msg, sizeof msg, "theseus: %s at address %#llx (host pc %#llx)%s", sig == SIGBUS ? "bus error" : "memory fault",
                     (unsigned long long)(uintptr_t)si->si_addr, host_pc, fn ? "" : "\n");
    if (fn && n > 0 && (size_t)n < sizeof msg)
        n += snprintf(msg + n, sizeof msg - (size_t)n, ", interpreting guest function %#llx\n", (unsigned long long)fn);
    if (n > 0) write(2, msg, (size_t)n < sizeof msg ? (size_t)n : sizeof msg - 1);
    signal(sig, SIG_DFL);
    raise(sig);
}

static void install_fault_report(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    if (theseus_abi_version != THESEUS_ABI_VERSION)
        rt_fatal("lifted code is for runtime ABI %u, this runtime is ABI %u", theseus_abi_version,
                 THESEUS_ABI_VERSION);
    const char *path = getenv("THESEUS_IMAGE");
    if (!path) path = theseus_image_path;
    load_image(path);
    const char *miss_log = getenv("THESEUS_MISS_LOG");
    if (!miss_log) miss_log = theseus_miss_log;
    rt_interp_init(path, miss_log, theseus_fn_table, theseus_fn_count);
    install_fault_report();

    static ThCtx ctx;
    ctx.excl_addr = ~0ull;
    size_t stack_size = 8u << 20;
    void *stack = mmap(NULL, stack_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack == MAP_FAILED) rt_fatal("cannot allocate the guest stack");
    ctx.x[30] = 0; // returning from the entry ends the program (see thread_main)
    plat_start(&ctx, (uint64_t)stack + stack_size);
    for (uint64_t pc = theseus_entry; pc; pc = ctx.pc) rt_lookup(&ctx, pc)(&ctx);
    return (int)ctx.x[0];
}
