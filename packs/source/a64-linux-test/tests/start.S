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
