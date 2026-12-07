    .text
    .globl _start
    .type _start, %function
_start:
    mov x29, #0
    mov x30, #0
    bl main
    mov x8, #93
    svc #0
    .size _start, . - _start

// long th_clone(u64 flags, void *stack, i32 *ptid, u64 tls, i32 *ctid, void (*fn)(void *), void *arg)
// The child runs fn(arg) on `stack`, then exits its thread.
    .globl th_clone
    .type th_clone, %function
th_clone:
    stp x5, x6, [x1, #-16]!
    mov x8, #220
    svc #0
    cbnz x0, 1f
    ldp x5, x6, [sp], #16
    mov x0, x6
    blr x5
    mov x0, #0
    mov x8, #93
    svc #0
1:  ret
    .size th_clone, . - th_clone
