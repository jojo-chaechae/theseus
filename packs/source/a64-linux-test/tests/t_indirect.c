// Code reached only through function pointers: object tables, callbacks in both directions, tail
// calls through pointers, and a switch behind a pointer. With symbols stripped, discovery cannot
// find these functions, so this is what the runtime's interpreter fallback runs.
#include "lib.h"

typedef struct Shape Shape;
typedef struct {
    u64 (*area)(const Shape *);
    u64 (*scale)(Shape *, u64);
    const char *name;
} ShapeOps;
struct Shape {
    const ShapeOps *ops;
    u64 a, b;
};

static u64 rect_area(const Shape *s) { return s->a * s->b; }
static u64 rect_scale(Shape *s, u64 k) { return s->a *= k, s->b *= k, rect_area(s); }
static u64 tri_area(const Shape *s) { return s->a * s->b / 2; }
static u64 tri_scale(Shape *s, u64 k) { return s->a *= k, s->b *= k, s->ops->area(s); }
static const ShapeOps rect_ops = {rect_area, rect_scale, "rect"};
static const ShapeOps tri_ops = {tri_area, tri_scale, "tri"};

typedef u64 (*unop)(u64);
static u64 inc(u64 x) { return x + 1; }
static u64 dbl(u64 x) { return x * 2; }
static u64 sq(u64 x) { return x * x; }
static u64 neg(u64 x) { return -x; }

static u64 pick(u64 x) {
    switch (opaque(x) % 9) {
    case 0: return x + 11;
    case 1: return x * 13;
    case 2: return x ^ 0xabc;
    case 3: return x >> 3;
    case 4: return x - 99;
    case 5: return ~x;
    case 6: return x * x;
    case 7: return x | 0x1000;
    default: return x;
    }
}

// Tail calls through a pointer: the compiler turns these into `br`.
__attribute__((noinline)) static u64 apply(unop f, u64 x) { return f(x); }
static u64 twice(u64 x);
static unop volatile chain[] = {inc, dbl, sq, neg, pick, twice};
static u64 twice(u64 x) { return apply(chain[x & 3], apply(chain[(x >> 2) & 3], x)); }

static u64 fold(const u64 *v, u64 n, u64 (*f)(u64, u64), u64 acc) {
    for (u64 i = 0; i < n; i++) acc = f(acc, v[i]);
    return acc;
}
static u64 f_add(u64 a, u64 b) { return a + b; }
static u64 f_mix(u64 a, u64 b) { return (a ^ b) * 0x100000001b3ull; }

// Recursion through a pointer.
static u64 (*volatile self_ref)(u64);
static u64 sum_down(u64 n) { return n == 0 ? 0 : n + self_ref(n - 1); }

int main(void) {
    Shape shapes[] = {{&rect_ops, 3, 4}, {&tri_ops, 6, 5}, {&rect_ops, 7, 1}, {&tri_ops, 9, 9}};
    for (u64 i = 0; i < 4; i++) {
        Shape *s = &shapes[opaque(i)];
        put(s->ops->name), put(" "), put_u64(s->ops->area(s)), put(" "), put_u64(s->ops->scale(s, 3)), nl();
        mix(s->a + s->b);
    }
    report("shapes");

    for (u64 i = 0; i < 40; i++) mix(apply(chain[opaque(i) % 6], i * 7 + 1));
    report("chain");

    u64 v[16];
    for (u64 i = 0; i < 16; i++) v[i] = i * i + 3;
    mix(fold(v, 16, opaque(1) ? f_add : f_mix, 0));
    mix(fold(v, 16, opaque(0) ? f_add : f_mix, 7));
    report("fold");

    self_ref = sum_down;
    mix(self_ref(opaque(200)));
    report("recursion");
    return (int)(checksum & 0x7f);
}
