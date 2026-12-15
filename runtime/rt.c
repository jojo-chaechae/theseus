// Core runtime: guest image mapping, function lookup, traps, and the process entry.
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif
#include "theseus/pal.h"
#include "theseus/rt.h"

// OS calls beyond those pal.h lists as the same everywhere go through the PAL.
#include <pthread.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
// A build that carries the guest image in the program defines these (ps4 payloads, which run
// without the build's files).
extern const uint8_t theseus_image_data[] __attribute__((weak));
extern const uint64_t theseus_image_size __attribute__((weak));

_Noreturn void rt_fatal(const char *fmt, ...) {
    char msg[1024] = "theseus: ";
    size_t n = strlen(msg);
    va_list ap;
    va_start(ap, fmt);
    int m = vsnprintf(msg + n, sizeof msg - n - 1, fmt, ap);
    va_end(ap);
    n = m < 0 ? n : n + (size_t)m < sizeof msg - 1 ? n + (size_t)m : sizeof msg - 2;
    msg[n++] = '\n';
    write(2, msg, n);
    pal_exit(70);
}

void rt_log(const char *fmt, ...) {
    char buf[2048], *msg = buf;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof buf && (msg = malloc((size_t)n + 1))) {
        va_start(ap, fmt);
        vsnprintf(msg, (size_t)n + 1, fmt, ap);
        va_end(ap);
    }
    size_t len = msg == buf && (size_t)n >= sizeof buf ? sizeof buf - 1 : (size_t)n;
    for (size_t at = 0; at < len;) {
        ssize_t w = write(2, msg + at, len - at);
        if (w <= 0) break;
        at += (size_t)w;
    }
    if (msg != buf) free(msg);
}

void rt_once(int *state, void (*f)(void)) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    if (__atomic_load_n(state, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&lock);
    if (!*state) {
        f();
        __atomic_store_n(state, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&lock);
}

// Indirect calls (virtual calls, returns through function pointers) land here
// constantly; a binary search over every lifted function costs a dozen cache
// misses, so each thread keeps a direct-mapped cache in front of it.
#define LOOKUP_CACHE_BITS 12
#define LOOKUP_CACHE (1u << LOOKUP_CACHE_BITS)
typedef struct {
    uint64_t addr;
    ThGuestFn fn;
} LookupSlot;

static inline size_t lookup_index(uint64_t addr) {
    // Fold each 16 KiB block's bits into the index. Indexing on only the low bits made functions
    // at the same offset in nearby blocks alias in the direct-mapped cache.
    uint64_t h = addr >> 2;
    h ^= h >> LOOKUP_CACHE_BITS;
    h ^= h >> (2 * LOOKUP_CACHE_BITS);
    h ^= h >> (4 * LOOKUP_CACHE_BITS);
    return (size_t)(h & (LOOKUP_CACHE - 1));
}

typedef struct ThThread ThThread;

// The core's state for one host thread (pal_tls), made on the thread's first need.
typedef struct {
    LookupSlot cache[LOOKUP_CACHE];
    uint32_t gen; // replaced_gen when the cache was last emptied
    ThThread *self; // NULL on threads rt_thread_spawn did not start
} RtLocal;

static RtLocal *local_new(void) {
    RtLocal *l = calloc(1, sizeof *l);
    if (!l) rt_fatal("out of memory for a thread's runtime state");
    pal_set_tls(l);
    return l;
}

static inline RtLocal *local(void) {
    RtLocal *l = pal_tls();
    return __builtin_expect(l != NULL, 1) ? l : local_new();
}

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
    RtLocal *l = local();
    uint32_t gen = atomic_load_explicit(&replaced_gen, memory_order_acquire);
    if (__builtin_expect(gen != l->gen, 0)) {
        memset(l->cache, 0, sizeof l->cache);
        l->gen = gen;
    }
    LookupSlot *slot = &l->cache[lookup_index(addr)];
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

// The host FP mode for a guest FPCR: the GIR mode (round to nearest even, exceptions masked), with
// FTZ and DAZ for FZ. Set in full when a guest thread starts: a host's initial mode need not be
// the GIR one (on the PS4 it is not).
static void host_fp_mode(uint32_t fpcr) {
#if defined(__x86_64__)
    _mm_setcsr(0x1f80u | (fpcr >> 24 & 1 ? 0x8040u : 0u));
#elif defined(__aarch64__)
    // The host's own FPCR: FZ as the guest's, everything else the GIR mode (all zero).
    __asm__ volatile("msr fpcr, %0" ::"r"((uint64_t)(fpcr & (1u << 24))));
#else
#error "runtime: no host FP mode for this architecture"
#endif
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
        uint64_t ns = pal_now_ns();
        return ns / 1000000000u * 19200000ull + ns % 1000000000u * 192ull / 10000ull;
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
        host_fp_mode((uint32_t)v);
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

struct ThThread {
    ThCtx ctx;
    void *data;
    jmp_buf exit;
};

static void *thread_main(void *arg) {
    ThThread *t = arg;
    local()->self = t;
    host_fp_mode(t->ctx.fpcr);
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
    free(pal_tls());
    pal_set_tls(NULL);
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
    pthread_attr_setstacksize(&a, pal_thread_stack_size());
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    int e = pthread_create(&th, &a, thread_main, t);
    pthread_attr_destroy(&a);
    if (e) rt_fatal("cannot start a host thread: %s", strerror(e));
}

static ThThread *self(void) {
    RtLocal *l = pal_tls();
    return l ? l->self : NULL;
}

void *rt_thread_data(void) { return self() ? self()->data : NULL; }

_Noreturn void rt_thread_exit(void) {
    if (!self()) rt_fatal("rt_thread_exit on the main guest thread");
    // Skips the lifted and interpreted frames of this thread; none of them own anything that
    // must be released except the interpreter's (see docs/dev/debt.md).
    longjmp(self()->exit, 1);
}

// ---- guest image -------------------------------------------------------------------------
// Guest addresses are host addresses: every PT_LOAD segment is mapped at its own vaddr.

static void rd(const uint8_t *b, size_t len, size_t off, void *out, size_t n) {
    if (off + n > len || off + n < off) rt_fatal("image: truncated ELF");
    memcpy(out, b + off, n);
}

static void map_range(uint64_t start, uint64_t end) {
    int e = pal_map_fixed(start, end - start);
    if (e)
        rt_fatal("image: cannot map guest range %#llx-%#llx: %s", (unsigned long long)start,
                 (unsigned long long)end, strerror(e));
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

static void load_image(const uint8_t *b, size_t len) {
    if (len < 64 || memcmp(b, "\x7f" "ELF", 4) != 0) rt_fatal("image: not an ELF file");

    uint64_t phoff;
    uint16_t phentsize, phnum;
    rd(b, len, 0x20, &phoff, 8);
    rd(b, len, 0x36, &phentsize, 2);
    rd(b, len, 0x38, &phnum, 2);
    // Segments that share a host page share its mapping (read-write: see docs/dev/debt.md).
    uint64_t page = pal_page_size();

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

static void report_fault(uint64_t addr, uint64_t pc, int bus) {
    char msg[256];
    uint64_t fn = rt_interp_current();
    int n = snprintf(msg, sizeof msg, "theseus: %s at address %#llx (host pc %#llx)%s", bus ? "bus error" : "memory fault",
                     (unsigned long long)addr, (unsigned long long)pc, fn ? "" : "\n");
    if (fn && n > 0 && (size_t)n < sizeof msg)
        n += snprintf(msg + n, sizeof msg - (size_t)n, ", interpreting guest function %#llx\n", (unsigned long long)fn);
    if (n > 0) write(2, msg, (size_t)n < sizeof msg ? (size_t)n : sizeof msg - 1);
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    if (theseus_abi_version != THESEUS_ABI_VERSION)
        rt_fatal("lifted code is for runtime ABI %u, this runtime is ABI %u", theseus_abi_version,
                 THESEUS_ABI_VERSION);
    const char *path = getenv("THESEUS_IMAGE");
    const uint8_t *image;
    size_t image_size;
    if (!path && theseus_image_data) {
        image = theseus_image_data, image_size = theseus_image_size;
    } else {
        if (!path) path = theseus_image_path;
        int e = pal_map_file(path, &image, &image_size);
        if (e) rt_fatal("image %s: %s", path, strerror(e));
    }
    load_image(image, image_size);
    const char *miss_log = getenv("THESEUS_MISS_LOG");
    if (!miss_log) miss_log = theseus_miss_log;
    rt_interp_init(image, image_size, miss_log, theseus_fn_table, theseus_fn_count);
    pal_on_fault(report_fault);

    static ThCtx ctx;
    ctx.excl_addr = ~0ull;
    host_fp_mode(ctx.fpcr);
    size_t stack_size = 8u << 20;
    void *stack = pal_map(stack_size);
    if (!stack) rt_fatal("cannot allocate the guest stack");
    ctx.x[30] = 0; // returning from the entry ends the program (see thread_main)
    plat_start(&ctx, (uint64_t)stack + stack_size);
    for (uint64_t pc = theseus_entry; pc; pc = ctx.pc) rt_lookup(&ctx, pc)(&ctx);
    return (int)ctx.x[0];
}
