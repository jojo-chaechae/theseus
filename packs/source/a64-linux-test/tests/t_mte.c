// Memory tagging: IRG, GMI, ADDG and SUBG, LDG, and the tag stores (STG, STZG, ST2G, STZ2G) with
// their writeback. A tag is compared only where it is deterministic: IRG draws a random tag and
// ADDG's tag offset is not modelled, so those results are compared with bits 59:56 masked. Tags
// are never put on pointers that are dereferenced, and the zeroing stores are checked by the
// bytes they clear.
#include "lib.h"

#define EXT ".arch_extension memtag\n "
#define TAG_MASK 0x0f00000000000000ull

static u64 rng = 0x853c49e6748fea9bull;
static u64 rnd(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}

static u8 *buf;

// An anonymous page with PROT_MTE: qemu-user keeps allocation tags only for such pages, and a tag
// store to any other page faults.
static u8 *map_mte(u64 len) {
    register long x8 __asm__("x8") = 222; // mmap
    register long x0 __asm__("x0") = 0;
    register long x1 __asm__("x1") = (long)len;
    register long x2 __asm__("x2") = 0x23; // PROT_READ | PROT_WRITE | PROT_MTE
    register long x3 __asm__("x3") = 0x22; // MAP_PRIVATE | MAP_ANONYMOUS
    register long x4 __asm__("x4") = -1;
    register long x5 __asm__("x5") = 0;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
    return (u8 *)x0;
}
static u64 strip(u64 p) { return p & ~TAG_MASK; }
static u64 rel(u64 p) { return strip(p) - (u64)buf; }

__attribute__((noinline)) static u64 irg(u64 p) {
    __asm__(EXT "irg %0, %0" : "+r"(p));
    return p;
}
__attribute__((noinline)) static u64 gmi(u64 p, u64 m) {
    u64 r;
    __asm__(EXT "gmi %0, %1, %2" : "=r"(r) : "r"(p), "r"(m));
    return r;
}
__attribute__((noinline)) static u64 ldg(u64 p) {
    __asm__(EXT "ldg %0, [%0]" : "+r"(p));
    return p;
}

#define ADDG_(fn, ins, a, b) \
    __attribute__((noinline)) static u64 fn(u64 p) { __asm__(EXT ins " %0, %0, #" #a ", #" #b : "+r"(p)); return p; }
ADDG_(addg_a, "addg", 16, 0)
ADDG_(addg_b, "addg", 48, 5)
ADDG_(addg_c, "addg", 240, 15)
ADDG_(subg_a, "subg", 32, 0)
ADDG_(subg_b, "subg", 64, 9)

// Tag stores on untagged pointers. STG only writes the tag (none is kept), so it changes no bytes.
__attribute__((noinline)) static u64 stg_post(u64 p) {
    u64 q = p;
    __asm__(EXT "stg %1, [%0], #16" : "+r"(q) : "r"(p) : "memory");
    return q;
}
__attribute__((noinline)) static u64 stg_pre(u64 p) {
    __asm__(EXT "stg %0, [%0, #-16]!" : "+r"(p) : : "memory");
    return p;
}
__attribute__((noinline)) static void stzg(u64 p) { __asm__(EXT "stzg %0, [%0, #32]" : : "r"(p) : "memory"); }
__attribute__((noinline)) static void st2g(u64 p) { __asm__(EXT "st2g %0, [%0, #16]" : : "r"(p) : "memory"); }
__attribute__((noinline)) static void stz2g(u64 p) { __asm__(EXT "stz2g %0, [%0]" : : "r"(p) : "memory"); }
__attribute__((noinline)) static u64 stzg_post(u64 p) {
    u64 q = p;
    __asm__(EXT "stzg %1, [%0], #-32" : "+r"(q) : "r"(p) : "memory");
    return q;
}

static void dump(void) {
    for (int i = 0; i < 512; i += 8) {
        u64 x;
        __builtin_memcpy(&x, buf + i, 8);
        mix(x);
    }
}

int main(void) {
    buf = map_mte(4096);
    for (int i = 0; i < 512; i++) buf[i] = (u8)(i * 37 + 11);
    u64 base = (u64)buf;

    // IRG: only bits 59:56 may differ from the input; GMI of an untagged pointer is Rm | 1.
    for (int i = 0; i < 16; i++) {
        u64 p = base + 64 + 16 * i, m = rnd();
        mix(strip(irg(p)) == p);
        mix(gmi(p, m));
        mix(gmi(p, 0) == 1);
    }
    report("irg");

    // ADDG and SUBG move the address by the scaled offset (tag bits masked, see above).
    for (int i = 0; i < 16; i++) {
        u64 p = base + 16 * i;
        mix(rel(addg_a(p)));
        mix(rel(addg_b(p)));
        mix(rel(addg_c(p)));
        mix(rel(subg_a(p + 256)));
        mix(rel(subg_b(p + 256)));
    }
    report("addg");

    // LDG on untagged memory returns the pointer with a zero tag.
    for (int i = 0; i < 16; i++) {
        u64 q = ldg(base + 16 * i);
        mix(q >> 56);
        mix(rel(q));
    }
    report("ldg");

    // Tag stores: the zeroing forms clear the granules at the aligned address; the others change no
    // bytes. Writeback goes to the base.
    for (int i = 0; i < 512; i++) buf[i] = (u8)(i * 13 + 5);
    mix(rel(stg_post(base + 64)));   // writeback to base + 80
    mix(rel(stg_pre(base + 128)));   // writeback to base + 112
    dump();
    stzg(base + 80);                 // clears base + 112 .. + 128
    dump();
    st2g(base + 192);                // no bytes change
    dump();
    stz2g(base + 256);               // clears base + 256 .. + 288
    dump();
    mix(rel(stzg_post(base + 400))); // clears base + 400 .. + 416, writeback to base + 368
    dump();
    report("stores");
    return (int)(checksum & 0x7f);
}
