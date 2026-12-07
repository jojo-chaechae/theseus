// Threads through raw clone: contended atomic counters, a compare-and-exchange loop, a spinlock
// around plain memory, 16-byte compare-and-exchange, min/max, sub-word atomics, TLS and thread
// ids, and joining through CLONE_CHILD_CLEARTID and futex. The child's first instruction (after
// the clone SVC) is never a function start, so it starts in the runtime's interpreter.
// difftest-variant: -lse -march=armv8.1-a
// difftest-expect-misses
#include "lib.h"

typedef unsigned __int128 u128;
long th_clone(u64 flags, void *stack, i32 *ptid, u64 tls, i32 *ctid, void (*fn)(void *), void *arg);

static long sys4(long n, long a, long b, long c, long d) {
    register long x8 __asm__("x8") = n, x0 __asm__("x0") = a, x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c, x3 __asm__("x3") = d;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3) : "memory");
    return x0;
}

#define NT 4
#define N 20000
#define FUTEX_WAIT 0 // shared, like the kernel's CLONE_CHILD_CLEARTID wake
#define CLONE_FLAGS 0x3d0f00 // VM FS FILES SIGHAND THREAD SYSVSEM SETTLS PARENT_SETTID CHILD_CLEARTID

static u8 stacks[NT][64 * 1024] __attribute__((aligned(16)));
static u64 tls_blocks[NT][4];
// As glibc does: the parent's copy of the id is the word the child's exit clears.
static i32 ctid[NT];
static long ptid[NT];

static u64 counter;
static u32 cas_sum;
static u32 lock;
static u64 plain_sum, plain_xor;
static u128 wide __attribute__((aligned(16)));
static i32 smax = -1000000, smin = 1000000;
static u16 c16;
static u8 bits8;
static i32 tids_seen[NT];
static u32 tls_ok;

typedef struct {
    u64 id;
} Arg;
static Arg args[NT];

static void spin_lock(u32 *l) {
    while (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(l, __ATOMIC_RELAXED)) sys4(124, 0, 0, 0, 0);
}
static void spin_unlock(u32 *l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }

static void worker(void *p) {
    u64 id = ((Arg *)p)->id;
    u64 tp;
    __asm__ volatile("mrs %0, tpidr_el0" : "=r"(tp));
    if (tp == (u64)&tls_blocks[id]) __atomic_fetch_add(&tls_ok, 1, __ATOMIC_RELAXED);
    tids_seen[id] = (i32)sys4(178, 0, 0, 0, 0);
    for (u64 i = 0; i < N; i++) {
        __atomic_fetch_add(&counter, 1, __ATOMIC_SEQ_CST);
        u32 old = __atomic_load_n(&cas_sum, __ATOMIC_RELAXED);
        while (!__atomic_compare_exchange_n(&cas_sum, &old, old + (u32)id + 1, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        }
        if ((i & 7) == 0) {
            spin_lock(&lock);
            plain_sum += id * i;
            plain_xor ^= (id + 1) * (i + 1) * 0x9e3779b97f4a7c15ull;
            spin_unlock(&lock);
        }
        if ((i & 15) == 0) {
            u128 w = __atomic_load_n(&wide, __ATOMIC_RELAXED), nw;
            do nw = w + ((u128)1 << 64 | (id + 1));
            while (!__atomic_compare_exchange_n(&wide, &w, nw, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
        }
        __atomic_fetch_max(&smax, (i32)(id * 1000 + i % 977) - 500, __ATOMIC_RELAXED);
        __atomic_fetch_min(&smin, (i32)(i % 1013) - (i32)id * 300, __ATOMIC_RELAXED);
        __atomic_fetch_add(&c16, (u16)(id + 1), __ATOMIC_RELAXED);
    }
    __atomic_fetch_or(&bits8, (u8)(1 << id), __ATOMIC_RELEASE);
}

int main(void) {
    for (u64 i = 0; i < NT; i++) {
        args[i].id = i;
        long r = th_clone(CLONE_FLAGS, stacks[i] + sizeof stacks[i], &ctid[i], (u64)&tls_blocks[i], &ctid[i],
                          worker, &args[i]);
        ptid[i] = r;
        if (r <= 0) {
            put("clone failed\n");
            return 1;
        }
    }
    for (u64 i = 0; i < NT; i++) {
        i32 v;
        while ((v = __atomic_load_n(&ctid[i], __ATOMIC_ACQUIRE)) != 0) sys4(98, (long)&ctid[i], FUTEX_WAIT, v, 0);
    }
    put("counter "), put_u64(counter), nl();
    put("cas_sum "), put_u64(cas_sum), nl();
    put("plain "), put_u64(plain_sum), put(" "), put_hex(plain_xor), nl();
    put("wide "), put_u64((u64)(wide >> 64)), put(" "), put_u64((u64)wide), nl();
    put("minmax "), put_i64(smax), put(" "), put_i64(smin), nl();
    put("sub-word "), put_u64(c16), put(" "), put_u64(bits8), nl();
    put("tls "), put_u64(tls_ok), nl();
    u64 distinct = 1;
    for (u64 i = 0; i < NT; i++)
        for (u64 j = 0; j < i; j++)
            if (tids_seen[i] == tids_seen[j] || tids_seen[i] != ptid[i]) distinct = 0;
    put("tids "), put_u64(distinct), nl();
    mix(counter), mix(cas_sum), mix(plain_sum), mix(plain_xor), mix((u64)wide), mix(smax), mix(smin), mix(c16);
    report("threads");
    return (int)(checksum & 0x7f);
}
