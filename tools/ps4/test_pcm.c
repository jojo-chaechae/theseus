// The device consumes stereo blocks. Service queues report source frames.
#include "../../runtime/pal/pcm.h"
#include <assert.h>
#include <stddef.h>

int main(void) {
    static Pcm mono = {.channels = 1, .rate = 32000, .head = PCM_CAPACITY - 1};
    static Pcm stereo = {.channels = 2, .rate = 48000};
    static Pcm surround = {.channels = 6, .rate = 48000};
    int16_t out[8];
    assert(pcm_push(&mono, (int16_t[]){0, 3000}, 2));
    assert(!pcm_push(&mono, NULL, PCM_CAPACITY));
    pcm_mix(&mono, out, 1);
    assert(mono.count == 2 && out[0] == 0 && out[1] == 0);
    pcm_mix(&mono, out, 3);
    assert(out[0] == 2000 && out[1] == 2000 && out[2] == 3000 && out[3] == 3000);
    assert(out[4] == 0 && out[5] == 0 && mono.count == 0 && mono.phase == 0);
    assert(pcm_push(&stereo, (int16_t[]){32000, -32000, 1, 2}, 2));
    assert(pcm_push(&surround, (int16_t[]){0, 0, 0, 4000, 2000, -2000}, 1));
    stereo.next = &surround;
    pcm_mix(&stereo, out, 2);
    assert(out[0] == INT16_MAX && out[1] == INT16_MIN && out[2] == 1 && out[3] == 2);
    assert(!stereo.count && !surround.count);
    return 0;
}
