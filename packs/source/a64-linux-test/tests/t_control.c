// Calls, recursion, function pointers, switches, loops, sorting.
#include "lib.h"

__attribute__((noinline)) static u64 fib(u64 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

__attribute__((noinline)) static u64 ack(u64 m, u64 n) {
    if (m == 0) return n + 1;
    if (n == 0) return ack(m - 1, 1);
    return ack(m - 1, ack(m, n - 1));
}

static u64 op_add(u64 a, u64 b) { return a + b; }
static u64 op_mul(u64 a, u64 b) { return a * b; }
static u64 op_xor(u64 a, u64 b) { return a ^ b; }
static u64 op_sub(u64 a, u64 b) { return a - b; }
static u64 (*const ops[])(u64, u64) = {op_add, op_mul, op_xor, op_sub};

__attribute__((noinline)) static u64 classify(u64 x) {
    switch (x % 11) {
    case 0: return 100;
    case 1: return x * 3;
    case 2: return x ^ 0x55;
    case 3: return 7;
    case 5: return x >> 1;
    case 7: return x + 1000;
    case 8: return ~x;
    case 10: return x * x;
    default: return x;
    }
}

__attribute__((noinline)) static u64 collatz(u64 n) {
    u64 steps = 0;
    while (n != 1) {
        n = (n & 1) ? 3 * n + 1 : n / 2;
        steps++;
    }
    return steps;
}

static int cmp_u64(const void *a, const void *b) {
    u64 x = *(const u64 *)a, y = *(const u64 *)b;
    return x < y ? -1 : x > y;
}

static int cmp_desc(const void *a, const void *b) { return -cmp_u64(a, b); }

__attribute__((noinline)) static void sort(u64 *v, u64 n, int (*cmp)(const void *, const void *)) {
    for (u64 i = 1; i < n; i++) {
        u64 x = v[i], j = i;
        while (j > 0 && cmp(&v[j - 1], &x) > 0) {
            v[j] = v[j - 1];
            j--;
        }
        v[j] = x;
    }
}

__attribute__((noinline)) static u64 state_machine(const char *s) {
    enum { A, B, C } st = A;
    u64 count = 0;
    for (; *s; s++) {
        switch (st) {
        case A: st = *s == 'x' ? B : A; break;
        case B: st = *s == 'y' ? C : (*s == 'x' ? B : A); break;
        case C: if (*s == 'z') count++; st = A; break;
        }
    }
    return count;
}

__attribute__((noinline, noreturn)) static void finish(u64 code) {
    report("total");
    register long x8 __asm__("x8") = 93;
    register long x0 __asm__("x0") = (long)(code & 0x7f);
    __asm__ volatile("svc #0" ::"r"(x8), "r"(x0));
    __builtin_unreachable();
}

int main(void) {
    u64 f = fib(opaque(24));
    put("fib(24) = "); put_u64(f); nl(); mix(f);
    u64 a = ack(2, opaque(3));
    put("ack(2,3) = "); put_u64(a); nl(); mix(a);
    u64 acc = 1;
    for (u64 i = 0; i < 64; i++) acc = ops[opaque(i) & 3](acc, i * 0x9e3779b97f4a7c15ull);
    put("ops = "); put_hex(acc); nl(); mix(acc);
    u64 cs = 0;
    for (u64 i = 0; i < 200; i++) cs += classify(opaque(i * 7));
    put("classify = "); put_u64(cs); nl(); mix(cs);
    u64 longest = 0, which = 0;
    for (u64 i = 1; i < 3000; i++) {
        u64 c = collatz(opaque(i));
        if (c > longest) longest = c, which = i;
    }
    put("collatz = "); put_u64(which); put(" "); put_u64(longest); nl(); mix(which); mix(longest);
    u64 v[40];
    for (u64 i = 0; i < 40; i++) v[i] = (opaque(i) * 0x2545f4914f6cdd1dull) >> 40;
    sort(v, 40, cmp_u64);
    for (u64 i = 0; i < 40; i++) mix(v[i]);
    put("sorted min/max = "); put_u64(v[0]); put(" "); put_u64(v[39]); nl();
    sort(v, 40, cmp_desc);
    put("desc first = "); put_u64(v[0]); nl(); mix(v[0]);
    u64 sm = state_machine("axyzxyzxxyzaxyqxyz");
    put("state machine = "); put_u64(sm); nl(); mix(sm);
    finish(checksum);
}
