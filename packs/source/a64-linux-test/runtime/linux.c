// Source platform pack "a64-linux-test": static AArch64 Linux programs that use a handful of
// syscalls. It exists to test the CPU front end against qemu-aarch64 before a real console
// platform; it is the smallest possible OS layer.
#include "theseus/rt.h"

#include <errno.h>
#include <unistd.h>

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
        ssize_t r = write((int)c->x[0], (const void *)c->x[1], (size_t)c->x[2]);
        c->x[0] = r < 0 ? (uint64_t)(int64_t)-errno : (uint64_t)r;
        return;
    }
    case 93: // exit
    case 94: // exit_group
        _exit((int)c->x[0]);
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
