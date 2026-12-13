// Installed applications own the display. Loader payloads leave the shell's devices alone.
#include "theseus/media.h"
#include "theseus/pal.h"
#include "theseus/rt.h"
#include <string.h>

#ifdef THESEUS_PAL_ORBIS_APP
int pal_media_available(void) { return 1; }
#include <orbis/VideoOut.h>
#include <orbis/libkernel.h>

enum { WIDTH = 1920, HEIGHT = 1080, BUFFERS = 2, ALIGN = 2 << 20 };
static struct {
    int handle;
    uint8_t *buffers[BUFFERS];
    int64_t serial;
} video;

static void check(int rc, const char *what) {
    if (rc < 0) rt_fatal("video: %s failed (%#x)", what, (unsigned)rc);
}

static void video_open(void) {
    video.handle = sceVideoOutOpen(ORBIS_VIDEO_USER_MAIN, ORBIS_VIDEO_OUT_BUS_MAIN, 0, NULL);
    check(video.handle, "open");
    // Write-combined direct memory readable by the display engine. Each buffer starts
    // on a 2 MiB boundary and stays registered for the lifetime of the application.
    size_t stride = (WIDTH * HEIGHT * 4 + ALIGN - 1) & ~(ALIGN - 1);
    off_t phys;
    void *mapping = NULL;
    check(sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), stride * BUFFERS, ALIGN, 3, &phys), "allocate");
    check(sceKernelMapDirectMemory(&mapping, stride * BUFFERS, 0x33, 0, phys, ALIGN), "map");
    for (int i = 0; i < BUFFERS; i++) video.buffers[i] = (uint8_t *)mapping + i * stride;
    OrbisVideoOutBufferAttribute attr = {0};
    sceVideoOutSetBufferAttribute(&attr, ORBIS_VIDEO_OUT_PIXEL_FORMAT_A8B8G8R8_SRGB,
        ORBIS_VIDEO_OUT_TILING_MODE_LINEAR, ORBIS_VIDEO_OUT_ASPECT_RATIO_16_9, WIDTH, HEIGHT, WIDTH);
    check(sceVideoOutRegisterBuffers(video.handle, 0, (void *const *)video.buffers, BUFFERS, &attr), "register");
    check(sceVideoOutSetFlipRate(video.handle, ORBIS_VIDEO_OUT_FLIP_60HZ), "flip rate");
}

int pal_video_present(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t pitch) {
    if (!video.serial) video_open();
    // Wait for the other buffer to be on screen before writing this one.
    while (video.serial) {
        OrbisVideoOutFlipStatus s = {0};
        check(sceVideoOutGetFlipStatus(video.handle, &s), "flip status");
        if (s.flipArg == video.serial) break;
        pal_sleep_ns(500000);
    }
    int index = video.serial % BUFFERS;
    uint8_t *out = video.buffers[index];
    for (unsigned y = 0; y < HEIGHT; y++, out += WIDTH * 4) {
        const uint8_t *row = rgba + (size_t)(y * height / HEIGHT) * pitch;
        if (width == WIDTH) memcpy(out, row, WIDTH * 4);
        else for (unsigned x = 0; x < WIDTH; x++) memcpy(out + x * 4, row + (x * width / WIDTH) * 4, 4);
    }
    __asm__ volatile("sfence" ::: "memory");
    check(sceVideoOutSubmitFlip(video.handle, index, ORBIS_VIDEO_OUT_FLIP_VSYNC, ++video.serial), "flip");
    if (video.serial == 2) rt_log("video: VideoOut confirmed first flip, %ux%u to 1920x1080\n", width, height);
    return 1;
}
#else
int pal_media_available(void) { return 0; }
int pal_video_present(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t pitch) { return 0; }
#endif
