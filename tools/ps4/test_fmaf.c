// theseus_fmaf (runtime/pal/fmaf.h) against the C library's fmaf, built with an FMA instruction.
#include "../../runtime/pal/fmaf.h"
#include <math.h>
#include <stdio.h>

static uint64_t state = 0x9e3779b97f4a7c15ull;
static uint32_t next(void) {
    state ^= state << 13, state ^= state >> 7, state ^= state << 17;
    return (uint32_t)(state >> 16);
}
static float bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}
static int same(float a, float b) {
    return memcmp(&a, &b, sizeof a) == 0 || (a != a && b != b);
}

int main(void) {
    int bad = 0;
    const float edge[] = {0.f, -0.f, 1.f, -1.f, 0x1p-149f, 0x1p-126f, 0x1.fffffep127f, INFINITY, -INFINITY, NAN,
                          1.f + 0x1p-23f, 1.f - 0x1p-24f, 3.f, 0x1p-75f, 0x1p64f};
    unsigned n = sizeof edge / sizeof *edge;
    for (unsigned i = 0; i < n; i++)
        for (unsigned j = 0; j < n; j++)
            for (unsigned k = 0; k < n; k++) {
                float x = edge[i], y = edge[j], z = edge[k];
                if (!same(theseus_fmaf(x, y, z), fmaf(x, y, z)) && bad++ < 10)
                    printf("fmaf(%a, %a, %a): %a, want %a\n", x, y, z, theseus_fmaf(x, y, z), fmaf(x, y, z));
            }
    for (long i = 0; i < 20000000; i++) {
        float x, y, z;
        uint32_t r = next();
        if (i & 1) {
            // Near-cancelling sums and halfway cases, where double rounding would show.
            x = bits(next()), y = bits(next());
            float p = x * y;
            z = (r & 2) ? -p : bits(((uint32_t)0) | (next() & 0x80000000u) | ((next() % 255u) << 23) | (r & 0x7fffff));
            if (r & 4) z = -p + bits((next() & 0x807fffffu) | (((next() % 60u) + 40u) << 23));
        } else {
            x = bits(next()), y = bits(next()), z = bits(next());
        }
        if (!same(theseus_fmaf(x, y, z), fmaf(x, y, z)) && bad++ < 10)
            printf("fmaf(%a, %a, %a): %a, want %a\n", x, y, z, theseus_fmaf(x, y, z), fmaf(x, y, z));
    }
    if (bad) {
        printf("%d wrong\n", bad);
        return 1;
    }
    puts("fmaf: ok");
    return 0;
}
