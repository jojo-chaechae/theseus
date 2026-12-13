// Fused multiply-add for a CPU without the instruction (the PS4's Jaguar). Lifted code turns
// each guest FMLA/FMADD into an fmaf call; the console's libc has one only across a module
// boundary. The product of two floats is exact in a double; the sum is taken with round-to-odd,
// which a double has enough bits for (53 >= 2 * 24 + 2) to round to the correctly rounded float.
#pragma once
#include <stdint.h>
#include <string.h>

static inline float theseus_fmaf(float x, float y, float z) {
    double xy = (double)x * y, s = xy + z;
    // The sum's rounding error (two-sum; xy is exact). NaN or infinity leaves it NaN.
    double b = s - xy, err = (xy - (s - b)) + ((double)z - b);
    if (err != 0 && err == err) {
        uint64_t bits;
        memcpy(&bits, &s, sizeof bits);
        if (!(bits & 1)) {
            // Toward the exact sum: away from zero when the error has s's sign.
            bits += (err > 0) == (s > 0) ? 1 : -1;
            memcpy(&s, &bits, sizeof s);
        }
    }
    return (float)s;
}
