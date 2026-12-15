// Guest-call state synchronization across direct calls and indirect dispatch through functions in
// separate 16 KiB blocks, covering the runtime's indirect-call lookup path and tail calls.
#ifndef DISPATCH_ITERS
#define DISPATCH_ITERS 32768
#endif
#include "lib.h"

#define COLLIDE_FN(N, MUL, ADD)                                                                          \
    __attribute__((noinline, aligned(16384))) static u64 collide_##N(u64 x) { return x * (MUL) + (ADD); }

COLLIDE_FN(0, 3, 1)
COLLIDE_FN(1, 5, 2)
COLLIDE_FN(2, 7, 3)
COLLIDE_FN(3, 9, 4)
COLLIDE_FN(4, 11, 5)
COLLIDE_FN(5, 13, 6)
COLLIDE_FN(6, 17, 7)
COLLIDE_FN(7, 19, 8)

typedef u64 (*dispatch_fn)(u64);
static dispatch_fn volatile collide_targets[] = {
    collide_0, collide_1, collide_2, collide_3, collide_4, collide_5, collide_6, collide_7,
};

u64 tail_dispatch(dispatch_fn fn, u64 x);
__asm__(".text\n"
        ".globl tail_dispatch\n"
        ".type tail_dispatch, %function\n"
        ".p2align 2\n"
        "tail_dispatch:\n"
        "  mov x16, x0\n"
        "  mov x0, x1\n"
        "  br x16\n"
        ".size tail_dispatch, . - tail_dispatch\n");

typedef struct {
    u64 x0_7[8];
    u64 x19_28[10];
    u64 x29;
    u64 sp;
    u64 d8_15[8];
    u64 stack_marker;
} SyncSnapshot;

static volatile SyncSnapshot dispatch_snapshot;
void probe_registers(void);

__asm__(".text\n"
        ".globl capture_sync\n"
        ".type capture_sync, %function\n"
        ".p2align 2\n"
        "capture_sync:\n"
        "  mov x9, x0\n"
        "  stp x0, x1, [x9, #0]\n"
        "  stp x2, x3, [x9, #16]\n"
        "  stp x4, x5, [x9, #32]\n"
        "  stp x6, x7, [x9, #48]\n"
        "  stp x19, x20, [x9, #64]\n"
        "  stp x21, x22, [x9, #80]\n"
        "  stp x23, x24, [x9, #96]\n"
        "  stp x25, x26, [x9, #112]\n"
        "  stp x27, x28, [x9, #128]\n"
        "  str x29, [x9, #144]\n"
        "  mov x10, sp\n"
        "  str x10, [x9, #152]\n"
        "  fmov x10, d8\n"
        "  str x10, [x9, #160]\n"
        "  fmov x10, d9\n"
        "  str x10, [x9, #168]\n"
        "  fmov x10, d10\n"
        "  str x10, [x9, #176]\n"
        "  fmov x10, d11\n"
        "  str x10, [x9, #184]\n"
        "  fmov x10, d12\n"
        "  str x10, [x9, #192]\n"
        "  fmov x10, d13\n"
        "  str x10, [x9, #200]\n"
        "  fmov x10, d14\n"
        "  str x10, [x9, #208]\n"
        "  fmov x10, d15\n"
        "  str x10, [x9, #216]\n"
        "  ldr x10, [sp, #176]\n"
        "  str x10, [x9, #224]\n"
        "  ret\n"
        ".size capture_sync, . - capture_sync\n"
        "\n"
        ".globl probe_registers\n"
        ".type probe_registers, %function\n"
        ".p2align 2\n"
        "probe_registers:\n"
        "  sub sp, sp, #240\n"
        "  stp x19, x20, [sp, #0]\n"
        "  stp x21, x22, [sp, #16]\n"
        "  stp x23, x24, [sp, #32]\n"
        "  stp x25, x26, [sp, #48]\n"
        "  stp x27, x28, [sp, #64]\n"
        "  stp x29, x30, [sp, #80]\n"
        "  str d8, [sp, #96]\n"
        "  str d9, [sp, #104]\n"
        "  str d10, [sp, #112]\n"
        "  str d11, [sp, #120]\n"
        "  str d12, [sp, #128]\n"
        "  str d13, [sp, #136]\n"
        "  str d14, [sp, #144]\n"
        "  str d15, [sp, #152]\n"
        "  mov x9, #0x5a5a\n"
        "  str x9, [sp, #176]\n"
        "  mov x1, #0x101\n"
        "  mov x2, #0x102\n"
        "  mov x3, #0x103\n"
        "  mov x4, #0x104\n"
        "  mov x5, #0x105\n"
        "  mov x6, #0x106\n"
        "  mov x7, #0x107\n"
        "  mov x19, #0x201\n"
        "  mov x20, #0x202\n"
        "  mov x21, #0x203\n"
        "  mov x22, #0x204\n"
        "  mov x23, #0x205\n"
        "  mov x24, #0x206\n"
        "  mov x25, #0x207\n"
        "  mov x26, #0x208\n"
        "  mov x27, #0x209\n"
        "  mov x28, #0x20a\n"
        "  mov x29, #0x301\n"
        "  mov x9, #0x401\n"
        "  fmov d8, x9\n"
        "  mov x9, #0x402\n"
        "  fmov d9, x9\n"
        "  mov x9, #0x403\n"
        "  fmov d10, x9\n"
        "  mov x9, #0x404\n"
        "  fmov d11, x9\n"
        "  mov x9, #0x405\n"
        "  fmov d12, x9\n"
        "  mov x9, #0x406\n"
        "  fmov d13, x9\n"
        "  mov x9, #0x407\n"
        "  fmov d14, x9\n"
        "  mov x9, #0x408\n"
        "  fmov d15, x9\n"
        "  adrp x0, dispatch_snapshot\n"
        "  add x0, x0, :lo12:dispatch_snapshot\n"
        "  bl capture_sync\n"
        "  ldp x19, x20, [sp, #0]\n"
        "  ldp x21, x22, [sp, #16]\n"
        "  ldp x23, x24, [sp, #32]\n"
        "  ldp x25, x26, [sp, #48]\n"
        "  ldp x27, x28, [sp, #64]\n"
        "  ldp x29, x30, [sp, #80]\n"
        "  ldr d8, [sp, #96]\n"
        "  ldr d9, [sp, #104]\n"
        "  ldr d10, [sp, #112]\n"
        "  ldr d11, [sp, #120]\n"
        "  ldr d12, [sp, #128]\n"
        "  ldr d13, [sp, #136]\n"
        "  ldr d14, [sp, #144]\n"
        "  ldr d15, [sp, #152]\n"
        "  add sp, sp, #240\n"
        "  ret\n"
        ".size probe_registers, . - probe_registers\n");

static u64 check_sync_snapshot(void) {
    probe_registers();
    u64 bad = 0;
    if (dispatch_snapshot.x0_7[0] != (u64)&dispatch_snapshot) bad++;
    for (u64 i = 1; i < 8; i++)
        if (dispatch_snapshot.x0_7[i] != 0x100 + i) bad++;
    for (u64 i = 0; i < 10; i++)
        if (dispatch_snapshot.x19_28[i] != 0x201 + i) bad++;
    if (dispatch_snapshot.x29 != 0x301) bad++;
    if (dispatch_snapshot.sp & 15) bad++;
    if (dispatch_snapshot.stack_marker != 0x5a5a) bad++;
    for (u64 i = 0; i < 8; i++)
        if (dispatch_snapshot.d8_15[i] != 0x401 + i) bad++;
    return bad;
}

static u64 run_dispatch(void) {
    u64 acc = 0x123456789abcdef0ull;
    for (u64 i = 0; i < DISPATCH_ITERS; i++) {
        u64 k = opaque(i);
        dispatch_fn fn = collide_targets[k & 7];
        u64 arg = acc ^ (k * 0x9e3779b97f4a7c15ull) ^ (k << 17);
        acc = fn(arg + 0x100 + (k & 31));
        if ((k & 3) == 0) acc = tail_dispatch(collide_targets[(k >> 3) & 7], acc + 0x55);
        acc ^= acc >> 29;
        acc += 0x9e3779b97f4a7c15ull;
    }
    return acc;
}

int main(void) {
    u64 sync_bad = check_sync_snapshot();
    if (sync_bad) put("sync-bad "), put_u64(sync_bad), nl();
    mix(sync_bad);
    report("sync");

    mix(run_dispatch());
    report("dispatch");
    return (int)(checksum & 0x7f);
}
