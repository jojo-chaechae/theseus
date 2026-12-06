// Memory: globals (data, bss), stack arrays, struct copies, sub-word loads, strings.
#include "lib.h"

struct rec {
    u8 a;
    i8 b;
    u16 c;
    i16 d;
    u32 e;
    i32 f;
    u64 g;
    char name[13];
};

static struct rec table[16] = {{1, -1, 0xffff, -2, 0xdeadbeef, -12345, 0x123456789abcdef0ull, "first"}};
static u8 sieve[20000];
static u64 bss_words[257];
static i32 mat_a[12][12], mat_b[12][12], mat_c[12][12];

__attribute__((noinline)) static void fill(struct rec *r, u64 i) {
    r->a = (u8)(i * 37);
    r->b = (i8)(i * 91);
    r->c = (u16)(i * 4099);
    r->d = (i16)(i * 7919 - 30000);
    r->e = (u32)(i * 2654435761u);
    r->f = (i32)(i * 40503 - 1000000);
    r->g = i * 0x9e3779b97f4a7c15ull;
    for (int k = 0; k < 12; k++) r->name[k] = (char)('a' + (i + k) % 26);
    r->name[12] = 0;
}

__attribute__((noinline)) static u64 sum_rec(const struct rec *r) {
    return (u64)r->a + (u64)(i64)r->b + r->c + (u64)(i64)r->d + r->e + (u64)(i64)r->f + r->g + strlen(r->name);
}

__attribute__((noinline)) static void reverse(char *s) {
    u64 n = strlen(s);
    for (u64 i = 0; i < n / 2; i++) {
        char t = s[i];
        s[i] = s[n - 1 - i];
        s[n - 1 - i] = t;
    }
}

struct node {
    struct node *next;
    u64 val;
};
static struct node pool[64];

int main(void) {
    for (u64 i = 1; i < 16; i++) fill(&table[i], opaque(i));
    u64 s = 0;
    for (u64 i = 0; i < 16; i++) s += sum_rec(&table[i]);
    put("records = "); put_hex(s); nl(); mix(s);

    struct rec copy = table[opaque(7)];
    copy.name[0] = 'Z';
    mix(sum_rec(&copy)); mix(memcmp(&copy, &table[7], sizeof copy) != 0);
    put("copy = "); put(copy.name); nl();

    u64 primes = 0, last = 0;
    for (u64 i = 2; i < sizeof sieve; i++) {
        if (sieve[i]) continue;
        primes++, last = i;
        for (u64 j = i * i; j < sizeof sieve; j += i) sieve[j] = 1;
    }
    put("primes = "); put_u64(primes); put(" last "); put_u64(last); nl(); mix(primes); mix(last);

    for (u64 i = 0; i < 257; i++) bss_words[i] = i * i ^ opaque(i << 32);
    u64 bw = 0;
    for (u64 i = 0; i < 257; i++) bw += bss_words[(i * 13) % 257];
    mix(bw);

    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) mat_a[i][j] = (i32)opaque(i * 3 - j), mat_b[i][j] = (i32)(j * j - i * 5);
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) {
            i32 acc = 0;
            for (int k = 0; k < 12; k++) acc += mat_a[i][k] * mat_b[k][j];
            mat_c[i][j] = acc;
        }
    i64 tr = 0;
    for (int i = 0; i < 12; i++) tr += mat_c[i][i] + mat_c[i][11 - i];
    put("matrix = "); put_i64(tr); nl(); mix((u64)tr);

    char buf[64];
    const char *msg = "The quick brown fox jumps over the lazy dog";
    memcpy(buf, msg, strlen(msg) + 1);
    reverse(buf);
    put("reversed = "); put(buf); nl();
    for (u64 i = 0; buf[i]; i++) mix((u64)(i8)buf[i] * (i + 1));

    for (u64 i = 0; i < 64; i++) pool[i].val = opaque(i) * 31 % 64, pool[i].next = i + 1 < 64 ? &pool[i + 1] : 0;
    struct node *head = 0, *n = &pool[0];
    while (n) {
        struct node *nx = n->next;
        n->next = head;
        head = n;
        n = nx;
    }
    u64 walk = 0, idx = 0;
    for (n = head; n; n = n->next) walk = walk * 3 + n->val + idx++;
    put("list = "); put_u64(walk); nl(); mix(walk);

    volatile u8 bytes[32];
    for (int i = 0; i < 32; i++) bytes[i] = (u8)(i * 29 + 200);
    u64 sx = 0;
    for (int i = 0; i + 8 <= 32; i += 3) {
        sx += *(volatile i8 *)&bytes[i];
        sx += *(volatile i16 *)&bytes[i];
        sx += *(volatile u16 *)&bytes[i + 1];
        sx += *(volatile i32 *)&bytes[i];
        sx += *(volatile u64 *)&bytes[i];
    }
    mix(sx);
    report("mem");
    return (int)(checksum & 0x7f);
}
