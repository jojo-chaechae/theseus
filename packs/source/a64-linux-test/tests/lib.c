#include "lib.h"

u64 checksum = 0xcbf29ce484222325ull;

static long sys3(long n, long a, long b, long c) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

u64 strlen(const char *s) {
    u64 n = 0;
    while (s[n]) n++;
    return n;
}

void put(const char *s) { sys3(64, 1, (long)s, (long)strlen(s)); }

void put_u64(u64 v) {
    char b[24];
    int i = 23;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    put(b + i);
}

void put_i64(i64 v) {
    if (v < 0) {
        put("-");
        put_u64(-(u64)v);
    } else {
        put_u64((u64)v);
    }
}

void put_hex(u64 v) {
    char b[19];
    b[0] = '0', b[1] = 'x';
    for (int i = 0; i < 16; i++) b[2 + i] = "0123456789abcdef"[(v >> (60 - 4 * i)) & 15];
    b[18] = 0;
    put(b);
}

void nl(void) { put("\n"); }

void mix(u64 v) { checksum = (checksum ^ v) * 0x100000001b3ull; }

void report(const char *what) {
    put(what);
    put(": ");
    put_hex(checksum);
    nl();
}

__attribute__((noinline)) u64 opaque(u64 v) {
    __asm__ volatile("" : "+r"(v));
    return v;
}

void *memcpy(void *d, const void *s, u64 n) {
    u8 *dd = d;
    const u8 *ss = s;
    while (n--) *dd++ = *ss++;
    return d;
}

void *memset(void *d, int c, u64 n) {
    u8 *dd = d;
    while (n--) *dd++ = (u8)c;
    return d;
}

int memcmp(const void *a, const void *b, u64 n) {
    const u8 *x = a, *y = b;
    for (u64 i = 0; i < n; i++)
        if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
