// The bounded decoded-frame queue releases both the frame and its pixel buffer.
#include <stdlib.h>
static void *old_pixels;
static int freed_old_pixels;
static void tracked_free(void *p) {
    if (p == old_pixels) freed_old_pixels++;
    free(p);
}
#define free tracked_free
#include "../packs/source/switch1/runtime/video.c"
#undef free

int main(void) {
    for (int i = 0; i < 101; i++) {
        DecFrame *frame = calloc(1, sizeof *frame);
        if (!frame) return 1;
        frame->y = malloc(32);
        if (!frame->y) return 1;
        if (i == 0) old_pixels = frame->y;
        queue_push(frame);
    }
    if (queue_len != 100 || freed_old_pixels != 1) return 2;
    DecFrame *f;
    while ((f = queue_pop())) {
        free(f->y);
        free(f);
    }
    return queue_len != 0 || queue_head || queue_tail;
}
