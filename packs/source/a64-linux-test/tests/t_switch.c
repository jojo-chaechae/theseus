// Dense switches that compilers lower to jump tables: byte, halfword and word tables, signed and
// unsigned selectors, biased ranges, nested switches, a switch inside a loop (state machine).
#include "lib.h"

__attribute__((noinline)) static u64 sw_small(u32 x, u64 y) {
    switch (x) {
    case 0: y += 1; break;
    case 1: y *= 3; break;
    case 2: y -= 7; break;
    case 3: y ^= 0x55; break;
    case 4: y <<= 2; break;
    case 5: y /= 3; break;
    case 6: y = ~y; break;
    case 7: y &= 12; break;
    case 9: y += 9; break;
    case 10: y |= 3; break;
    case 11: y *= y; break;
    default: return 1;
    }
    return y;
}

__attribute__((noinline)) static i64 sw_biased(i32 x) {
    switch (x) {
    case -3: return 31;
    case -2: return opaque(5) * 7;
    case -1: return -9;
    case 0: return opaque(0) + 77;
    case 1: return 1234;
    case 2: return opaque(2) << 20;
    case 3: return -88888;
    case 4: return 4;
    case 6: return opaque(6) ^ 0x6666;
    case 7: return 700;
    default: return -1;
    }
}

// Many cases with big bodies so that byte offsets do not fit.
#define C(n) case n: acc = acc * (n + 3) + opaque(n); acc ^= acc >> 7; acc += n * 0x9e37; break;
__attribute__((noinline)) static u64 sw_big(u64 x, u64 acc) {
    switch (x) {
        C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15)
        C(16) C(17) C(18) C(19) C(20) C(21) C(22) C(23) C(24) C(25) C(26) C(27) C(28) C(29) C(30)
        C(31) C(32) C(33) C(34) C(35) C(36) C(37) C(38) C(39) C(40) C(41) C(42) C(43) C(44) C(45)
        C(46) C(47) C(48) C(49) C(50) C(51) C(52) C(53) C(54) C(55) C(56) C(57) C(58) C(59) C(60)
        C(61) C(62) C(63)
    default: acc = 0; break;
    }
    return acc;
}

__attribute__((noinline)) static u64 sw_nested(u32 a, u32 b) {
    switch (a & 7) {
    case 0:
        switch (b % 6) {
        case 0: return opaque(10) * b; case 1: return opaque(11) + b; case 2: return opaque(12) ^ b;
        case 3: return opaque(13) - b; case 4: return opaque(14) << b; default: return opaque(15) >> b;
        }
    case 1: return a + b;
    case 2: return a * b;
    case 3: return a ^ b;
    case 4:
        switch (b & 7) {
        case 0: return opaque(40) * a; case 1: return opaque(41) + a; case 2: return opaque(42) ^ a;
        case 3: return opaque(43) - a; case 4: return opaque(44) | a; case 5: return opaque(45) & a;
        case 6: return opaque(46) * 3; default: return opaque(47) + 3 * a;
        }
    case 5: return a - b;
    case 6: return a | b;
    default: return a & b;
    }
}

// A small interpreter: the dispatch is a switch in a loop.
enum { OP_PUSH, OP_ADD, OP_MUL, OP_DUP, OP_SWAP, OP_DROP, OP_JNZ, OP_DEC, OP_HALT };
__attribute__((noinline)) static u64 run(const u8 *code) {
    u64 st[16];
    int sp = 0, pc = 0;
    for (;;) {
        switch (code[pc++]) {
        case OP_PUSH: st[sp++] = code[pc++]; break;
        case OP_ADD: sp--; st[sp - 1] += st[sp]; break;
        case OP_MUL: sp--; st[sp - 1] *= st[sp]; break;
        case OP_DUP: st[sp] = st[sp - 1]; sp++; break;
        case OP_SWAP: { u64 t = st[sp - 1]; st[sp - 1] = st[sp - 2]; st[sp - 2] = t; } break;
        case OP_DROP: sp--; break;
        case OP_JNZ: { u8 t = code[pc++]; if (st[sp - 1]) pc = t; } break;
        case OP_DEC: st[sp - 1]--; break;
        case OP_HALT: return st[0];
        case 9: st[sp - 1] = opaque(st[sp - 1]) ^ 9; break;
        case 10: st[sp - 1] = opaque(st[sp - 1]) + 10; break;
        case 11: st[sp - 1] = opaque(st[sp - 1]) * 11; break;
        default: return 0xdead;
        }
    }
}

int main(void) {
    for (u32 i = 0; i < 14; i++) mix(sw_small(i, 1000 + i));
    report("sw_small");
    for (i32 i = -5; i < 10; i++) mix((u64)sw_biased(i));
    report("sw_biased");
    u64 acc = 1;
    for (u64 i = 0; i < 70; i++) acc = sw_big(opaque(i), acc + 1);
    mix(acc);
    report("sw_big");
    for (u32 a = 0; a < 9; a++)
        for (u32 b = 0; b < 9; b++) mix(sw_nested(a, b));
    report("sw_nested");
    // acc = 1; n = 10; loop: acc *= n; n--; while n
    static const u8 prog[] = {OP_PUSH, 1, OP_PUSH, 10, OP_DUP, OP_SWAP, OP_DROP, OP_SWAP,
                              OP_PUSH, 0, OP_ADD, OP_SWAP, OP_DUP, OP_JNZ, 16, OP_HALT,
                              OP_SWAP, OP_PUSH, 0, OP_ADD, OP_SWAP, OP_DUP, OP_PUSH, 0, OP_ADD,
                              OP_SWAP, OP_DROP, OP_SWAP, OP_DUP, OP_PUSH, 0, OP_ADD, OP_SWAP,
                              OP_DROP, OP_SWAP, OP_DEC, OP_DUP, OP_JNZ, 16, OP_DROP, OP_HALT};
    mix(run(prog));
    report("interp");
    return (int)(checksum & 0x7f);
}
