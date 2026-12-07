// Returns that do not go back to the instruction after their call: a callee that returns
// straight to its caller's caller (a position-independent "where am I" trick loaders use), and
// a hand-written setjmp / longjmp that leaves several frames at once. After the longjmp the
// guest runs on in code no host frame is waiting for (the rest of trial, main and _start), so
// the lift build interprets those continuations.
// difftest-expect-misses
#include "lib.h"

// Returns the address of the word after its inner `bl`; the inner function returns straight to
// this function's caller.
u32 *here(void);
__asm__(".text\n .globl here\n .p2align 2\n here:\n"
        "  mov x9, x30\n"
        "  bl 1f\n"
        "  .word 0x5eed1234\n"
        "1:\n"
        "  mov x0, x30\n"
        "  mov x30, x9\n"
        "  ret\n");

// x19-x30 and sp; returns 0 when saving, the value passed to jump when jumped to.
typedef u64 jbuf[14];
long save(jbuf b);
_Noreturn void jump(jbuf b, long v);
__asm__(".text\n .globl save\n .p2align 2\n save:\n"
        "  stp x19, x20, [x0, #0]\n stp x21, x22, [x0, #16]\n stp x23, x24, [x0, #32]\n"
        "  stp x25, x26, [x0, #48]\n stp x27, x28, [x0, #64]\n stp x29, x30, [x0, #80]\n"
        "  mov x9, sp\n str x9, [x0, #96]\n"
        "  mov x0, #0\n ret\n"
        ".globl jump\n .p2align 2\n jump:\n"
        "  ldp x19, x20, [x0, #0]\n ldp x21, x22, [x0, #16]\n ldp x23, x24, [x0, #32]\n"
        "  ldp x25, x26, [x0, #48]\n ldp x27, x28, [x0, #64]\n ldp x29, x30, [x0, #80]\n"
        "  ldr x9, [x0, #96]\n mov sp, x9\n"
        "  cmp x1, #0\n cinc x0, x1, eq\n ret\n");

static jbuf env;
static volatile int depth_reached;

__attribute__((noinline)) static u64 dive(int n, u64 acc) {
    if (n == 0) {
        depth_reached = 1;
        jump(env, (long)(acc & 0xffff) | 1);
    }
    u64 r = dive(n - 1, acc * 31 + (u64)n);
    mix(r); // never runs: the jump leaves every frame
    return r + 1;
}

__attribute__((noinline)) static long trial(int n, u64 seed) {
    u64 keep = opaque(seed) ^ 0xabcdef; // lives across save() in a callee-saved register
    long v = save(env);
    if (v == 0) {
        dive(n, seed);
        return -1;
    }
    mix(keep);
    return v;
}

int main(void) {
    for (int i = 0; i < 20; i++) {
        u32 *p = here();
        mix(*p);
        mix((u64)p & 3);
    }
    report("here");
    for (int i = 0; i < 30; i++) {
        depth_reached = 0;
        long v = trial(i % 7, (u64)i * 0x9e3779b9u);
        mix((u64)v);
        mix(depth_reached);
    }
    report("longjmp");
    return (int)(checksum & 0x7f);
}
