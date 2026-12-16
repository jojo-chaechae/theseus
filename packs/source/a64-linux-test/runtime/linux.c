// Source platform pack "a64-linux-test": static AArch64 Linux programs that use a handful of
// syscalls. It exists to test the CPU front end against qemu-aarch64 before a real console
// platform; it is the smallest possible OS layer.
#include "theseus/pal.h"
#include "theseus/rt.h"

#include <sched.h>
#include <stdint.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <unistd.h>

// Per guest thread. Thread ids are our own, not the host's: the parent needs the child's id before
// the child runs (CLONE_PARENT_SETTID).
typedef struct {
    int32_t tid;
    uint64_t clear_ctid; // CLONE_CHILD_CLEARTID / set_tid_address
} LinuxThread;

static LinuxThread main_thread = {1000, 0};
static int32_t next_tid = 1001;

static LinuxThread *me(void) {
    LinuxThread *t = rt_thread_data();
    return t ? t : &main_thread;
}

// Linux error numbers, as the guest sees them.
enum {
    L_EINTR = 4,
    L_EIO = 5,
    L_EAGAIN = 11,
    L_ETIMEDOUT = 110,
};

enum {
    L_FUTEX_WAIT = 0,
    L_FUTEX_WAKE = 1,
    L_FUTEX_PRIVATE_FLAG = 128,
};

enum {
    L_CLONE_VM = 0x100,
    L_CLONE_FS = 0x200,
    L_CLONE_FILES = 0x400,
    L_CLONE_SIGHAND = 0x800,
    L_CLONE_THREAD = 0x10000,
    L_CLONE_SYSVSEM = 0x40000,
    L_CLONE_SETTLS = 0x80000,
    L_CLONE_PARENT_SETTID = 0x100000,
    L_CLONE_CHILD_CLEARTID = 0x200000,
    L_CLONE_CHILD_SETTID = 0x1000000,
};

// clone(flags, newsp, parent_tid, tls, child_tid): threads only. The child continues after the
// SVC with x0 = 0, which is never a function start, so it starts in the interpreter until a build
// takes the logged address as a root.
static uint64_t sys_clone(ThCtx *c) {
    uint64_t flags = c->x[0];
    const uint64_t need = L_CLONE_VM | L_CLONE_SIGHAND | L_CLONE_THREAD;
    const uint64_t known = need | L_CLONE_FS | L_CLONE_FILES | L_CLONE_SYSVSEM | L_CLONE_SETTLS |
                           L_CLONE_PARENT_SETTID | L_CLONE_CHILD_CLEARTID | L_CLONE_CHILD_SETTID;
    if ((flags & need) != need || (flags & ~known))
        rt_fatal("a64-linux-test: clone flags %#llx: only threads are supported",
                 (unsigned long long)flags);
    LinuxThread *t = malloc(sizeof *t);
    if (!t) rt_fatal("out of memory in clone");
    int32_t tid = __atomic_fetch_add(&next_tid, 1, __ATOMIC_RELAXED);
    t->tid = tid;
    t->clear_ctid = flags & L_CLONE_CHILD_CLEARTID ? c->x[4] : 0;
    if (flags & L_CLONE_PARENT_SETTID) *(int32_t *)c->x[2] = tid;
    if (flags & L_CLONE_CHILD_SETTID) *(int32_t *)c->x[4] = tid;
    ThCtx child = *c;
    child.x[0] = 0;
    if (c->x[1]) child.sp = c->x[1];
    if (flags & L_CLONE_SETTLS) child.tpidr = c->x[3];
    child.pc = c->pc + 4;
    rt_thread_spawn(&child, t);
    return (uint64_t)tid; // not t->tid: the child may already have exited and freed t
}

static _Noreturn void thread_exit(int code) {
    LinuxThread *t = rt_thread_data();
    if (!t) pal_exit(code); // the main thread: see docs/dev/debt.md
    if (t->clear_ctid) {
        __atomic_store_n((int32_t *)t->clear_ctid, 0, __ATOMIC_SEQ_CST);
        pal_wake((uint32_t *)t->clear_ctid, 1);
    }
    free(t);
    rt_thread_exit();
}

void plat_start(ThCtx *c, uint64_t stack_top) {
    // Linux's initial stack: argc, argv[] NULL, envp[] NULL, auxv AT_NULL.
    uint64_t sp = (stack_top - 64) & ~15ull;
    uint64_t *s = (uint64_t *)sp;
    for (int i = 0; i < 6; i++) s[i] = 0;
    c->sp = sp;
}

void plat_svc(ThCtx *c, uint32_t imm) {
    (void)imm;
    switch (c->x[8]) {
    case 64: { // write
        // Error numbers differ between hosts (see pal.h); every failure is EIO here.
        ssize_t r = write((int)c->x[0], (const void *)c->x[1], (size_t)c->x[2]);
        c->x[0] = r < 0 ? (uint64_t)-L_EIO : (uint64_t)r;
        return;
    }
    case 93: // exit
        thread_exit((int)c->x[0]);
    case 94: // exit_group
        pal_exit((int)c->x[0]);
    case 96: // set_tid_address
        me()->clear_ctid = c->x[0];
        c->x[0] = (uint64_t)me()->tid;
        return;
    case 98: { // futex: guest addresses are host addresses. WAIT with a relative timeout and WAKE.
        int cmd = (int)c->x[1] & ~L_FUTEX_PRIVATE_FLAG;
        if (cmd == L_FUTEX_WAIT) {
            const int64_t *ts = (const int64_t *)c->x[3]; // tv_sec, tv_nsec: the same on both sides
            static const int64_t err[] = {[PAL_WOKEN] = 0, [PAL_AGAIN] = -L_EAGAIN, [PAL_TIMEDOUT] = -L_ETIMEDOUT,
                                          [PAL_INTERRUPTED] = -L_EINTR};
            c->x[0] = (uint64_t)err[pal_wait((uint32_t *)c->x[0], (uint32_t)c->x[2], ts ? ts[0] * 1000000000 + ts[1] : -1)];
            return;
        }
        if (cmd == L_FUTEX_WAKE) {
            // Linux returns how many woke; the PAL does not know, so this says none did.
            pal_wake((uint32_t *)c->x[0], (int32_t)c->x[2]);
            c->x[0] = 0;
            return;
        }
        rt_fatal("a64-linux-test: futex op %#llx", (unsigned long long)c->x[1]);
    }
    case 124: // sched_yield
        sched_yield();
        c->x[0] = 0;
        return;
    case 178: // gettid
        c->x[0] = (uint64_t)me()->tid;
        return;
    case 220: // clone
        c->x[0] = sys_clone(c);
        return;
    case 222: { // mmap: anonymous private memory only. PROT_MTE (0x20) is dropped: tags are not kept.
        int prot = (int)c->x[2] & ~0x20;
        if (!(c->x[3] & 0x20) || c->x[4] != (uint64_t)-1) // MAP_ANONYMOUS, fd -1
            rt_fatal("a64-linux-test: mmap of a file");
        void *p = mmap(NULL, (size_t)c->x[1], prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            rt_fatal("a64-linux-test: mmap failed");
        c->x[0] = (uint64_t)p;
        return;
    }
    }
    rt_fatal("a64-linux-test: unsupported syscall %llu at %#llx", (unsigned long long)c->x[8],
             (unsigned long long)c->pc);
}

int plat_sysread(ThCtx *c, uint32_t reg, uint64_t *out) {
    (void)c, (void)reg, (void)out;
    return 0;
}

int plat_syswrite(ThCtx *c, uint32_t reg, uint64_t v) {
    (void)c, (void)reg, (void)v;
    return 0;
}
