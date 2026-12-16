// Pointer authentication: sign-then-authenticate round trips for every key (signed values are never
// printed, they differ between the reference and the model), XPAC on signed pointers, the return
// and branch forms (PACIASP/RETAA, PACIBSP/RETAB, BLRAA, BRAA, BLRAAZ, BRAAZ), LDRAA and LDRAB with
// writeback, and PACGA checked for its shape only (its value is keyed, so it is never compared).
#include "lib.h"

#define EXT ".arch_extension pauth\n "

static u64 cells[64];
static u64 rng = 0x2545f4914f6cdd1dull;
static u64 rnd(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}
static u64 rel(u64 p) { return p - (u64)cells; }

#define PAC2(fn, ins) \
    __attribute__((noinline)) static u64 fn(u64 p, u64 m) { __asm__(EXT ins " %0, %1" : "+r"(p) : "r"(m)); return p; }
#define PAC1(fn, ins) \
    __attribute__((noinline)) static u64 fn(u64 p) { __asm__(EXT ins " %0" : "+r"(p)); return p; }

PAC2(pacia, "pacia")
PAC2(pacib, "pacib")
PAC2(pacda, "pacda")
PAC2(pacdb, "pacdb")
PAC2(autia, "autia")
PAC2(autib, "autib")
PAC2(autda, "autda")
PAC2(autdb, "autdb")
PAC1(paciza, "paciza")
PAC1(pacizb, "pacizb")
PAC1(pacdza, "pacdza")
PAC1(pacdzb, "pacdzb")
PAC1(autiza, "autiza")
PAC1(autizb, "autizb")
PAC1(autdza, "autdza")
PAC1(autdzb, "autdzb")
PAC1(xpaci, "xpaci")
PAC1(xpacd, "xpacd")

__attribute__((noinline)) static u64 pacga(u64 x, u64 y) {
    u64 r;
    __asm__(EXT "pacga %0, %1, %2" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

// A leaf that signs its return address (PACIASP / PACIBSP) and returns through RETAA / RETAB.
// The control transfers below use signed pointers; the callee is an ordinary C function.
__asm__(
    ".pushsection .text\n"
    ".arch_extension pauth\n"
    ".globl pa_ret_a\n .type pa_ret_a,%function\n"
    "pa_ret_a:\n"
    " paciasp\n stp x29, x30, [sp, #-16]!\n mov x29, sp\n"
    " add x0, x0, #1\n"
    " ldp x29, x30, [sp], #16\n retaa\n"
    ".globl pa_ret_b\n .type pa_ret_b,%function\n"
    "pa_ret_b:\n"
    " pacibsp\n stp x29, x30, [sp, #-16]!\n mov x29, sp\n"
    " add x0, x0, #2\n"
    " ldp x29, x30, [sp], #16\n retab\n"
    ".globl pa_blraa\n .type pa_blraa,%function\n"
    "pa_blraa:\n"
    " paciasp\n stp x29, x30, [sp, #-16]!\n mov x29, sp\n"
    " mov x16, x0\n mov x17, x1\n mov x0, x2\n"
    " blraa x16, x17\n"
    " ldp x29, x30, [sp], #16\n retaa\n"
    ".globl pa_blraaz\n .type pa_blraaz,%function\n"
    "pa_blraaz:\n"
    " paciasp\n stp x29, x30, [sp, #-16]!\n mov x29, sp\n"
    " mov x16, x0\n mov x0, x1\n"
    " blraaz x16\n"
    " ldp x29, x30, [sp], #16\n retaa\n"
    ".globl pa_braa\n .type pa_braa,%function\n"
    "pa_braa:\n"
    " mov x16, x0\n mov x17, x1\n mov x0, x2\n"
    " braa x16, x17\n"
    ".globl pa_brab\n .type pa_brab,%function\n"
    "pa_brab:\n"
    " mov x16, x0\n mov x17, x1\n mov x0, x2\n"
    " brab x16, x17\n"
    ".globl pa_braaz\n .type pa_braaz,%function\n"
    "pa_braaz:\n"
    " mov x16, x0\n mov x0, x1\n"
    " braaz x16\n"
    ".popsection\n");

extern u64 pa_ret_a(u64 x);
extern u64 pa_ret_b(u64 x);
extern u64 pa_blraa(u64 fp, u64 mod, u64 arg);
extern u64 pa_blraaz(u64 fp, u64 arg);
extern u64 pa_braa(u64 fp, u64 mod, u64 arg);
extern u64 pa_brab(u64 fp, u64 mod, u64 arg);
extern u64 pa_braaz(u64 fp, u64 arg);

__attribute__((noinline)) static u64 callee(u64 x) { return x * 7 + 3; }

// LDRAA and LDRAB authenticate the base with a zero modifier (keys A and B), so sign it with PACDZA
// and PACDZB.
__attribute__((noinline)) static void ldraa_off(u64 p, u64 *got) {
    u64 v;
    __asm__ volatile(EXT "pacdza %0\n ldraa %1, [%0, #8]\n" : "+r"(p), "=r"(v));
    *got = v;
}
__attribute__((noinline)) static u64 ldrab_pre(u64 p, u64 *got) {
    u64 v;
    __asm__ volatile(EXT "pacdzb %0\n ldrab %1, [%0, #-8]!\n" : "+r"(p), "=r"(v));
    *got = v;
    return p;
}

int main(void) {
    for (int i = 0; i < 64; i++) cells[i] = rnd() ^ (u64)i;
    for (int i = 1; i < 60; i++) {
        u64 p = (u64)&cells[i], m = rnd();
        u64 s;
        s = pacia(p, m); mix(rel(autia(s, m))); mix(rel(xpaci(s)));
        s = pacib(p, m); mix(rel(autib(s, m)));
        s = pacda(p, m); mix(rel(autda(s, m)));
        s = pacdb(p, m); mix(rel(autdb(s, m)));
        s = paciza(p); mix(rel(autiza(s)));
        s = pacizb(p); mix(rel(autizb(s)));
        s = pacdza(p); mix(rel(autdza(s))); mix(rel(xpacd(s)));
        s = pacdzb(p); mix(rel(autdzb(s)));
        mix(cells[i] ^ 0);
    }
    report("pac");
    for (int i = 1; i < 60; i++) {
        u64 x = (u64)i * 11;
        mix(pa_ret_a(x));
        mix(pa_ret_b(x));
        u64 fp = (u64)callee, m = rnd();
        mix(pa_blraa(pacia(fp, m), m, x));
        mix(pa_blraaz(paciza(fp), x));
        mix(pa_braa(pacia(fp, m), m, x));
        mix(pa_brab(pacib(fp, m), m, x));
        mix(pa_braaz(paciza(fp), x));
    }
    report("branch");
    for (int i = 1; i < 60; i++) {
        u64 got, q;
        ldraa_off((u64)&cells[i], &got);
        mix(got);
        q = ldrab_pre((u64)&cells[i], &got);
        mix(got);
        mix(rel(q));
    }
    report("ldra");
    for (u64 i = 0; i < 64; i++) {
        u64 x = rnd(), y = rnd();
        u64 g = pacga(x, y);
        mix((g & 0xffffffffull) == 0);
        mix(g == pacga(x, y));
    }
    report("pacga");
    return (int)(checksum & 0x7f);
}
