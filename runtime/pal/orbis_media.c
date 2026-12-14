// Installed applications own the display. Loader payloads leave the shell's devices alone.
#include "theseus/media.h"
#include "theseus/pal.h"
#include "theseus/rt.h"
#include <string.h>

#include <orbis/libkernel.h>

int pal_gpu_neo(void) { return sceKernelIsNeoMode() == 1; }

#ifdef THESEUS_PAL_ORBIS_APP
int pal_media_available(void) { return 1; }
#include <orbis/VideoOut.h>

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
    if (width == WIDTH) {
        for (unsigned y = 0; y < HEIGHT; y++, out += WIDTH * 4) {
            const uint8_t *row = rgba + (size_t)(y * height / HEIGHT) * pitch;
            memcpy(out, row, WIDTH * 4);
        }
    } else {
        static uint32_t cached_w, x_map[WIDTH], row_buf[WIDTH];
        if (cached_w != width) {
            for (unsigned x = 0; x < WIDTH; x++) x_map[x] = x * width / WIDTH;
            cached_w = width;
        }
        unsigned prev_sy = ~0u;
        for (unsigned y = 0; y < HEIGHT; y++, out += WIDTH * 4) {
            unsigned sy = y * height / HEIGHT;
            if (sy != prev_sy) {
                const uint32_t *src = (const uint32_t *)(rgba + (size_t)sy * pitch);
                for (unsigned x = 0; x < WIDTH; x++) row_buf[x] = src[x_map[x]];
                prev_sy = sy;
            }
            memcpy(out, row_buf, WIDTH * 4);
        }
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

#ifdef THESEUS_PAL_ORBIS_APP
#include <orbis/Pad.h>
#include <orbis/UserService.h>

static int user_once, user_id = -1;
static void initial_user(void) {
    int rc = sceUserServiceInitialize(NULL);
    if (rc >= 0 || (uint32_t)rc == ORBIS_USER_SERVICE_ERROR_ALREADY_INITIALIZED)
        rc = sceUserServiceGetInitialUser(&user_id);
    if (rc < 0) {
        user_id = -1;
        rt_log("media: no initial user (%#x)\n", (unsigned)rc);
    }
}

static int axis(uint8_t v) {
    int d = v - 128;
    return d * 32767 / (d < 0 ? 128 : 127);
}

uint32_t pal_pad_read(int32_t axes[4]) {
    static int handle = -1, connected = -1;
    static uint64_t retry;
    memset(axes, 0, 4 * sizeof(*axes));
    if (handle < 0) {
        if (pal_now_ns() < retry) return 0;
        rt_once(&user_once, initial_user);
        if (user_id < 0) return 0;
        static int initialized;
        if (!initialized) {
            int rc = scePadInit();
            if (rc < 0) {
                rt_log("pad: init failed (%#x)\n", (unsigned)rc);
                retry = pal_now_ns() + 5000000000ull;
                return 0;
            }
            initialized = 1;
        }
        handle = scePadOpen(user_id, ORBIS_PAD_PORT_TYPE_STANDARD, 0, NULL);
        if (handle < 0) {
            rt_log("pad: open failed (%#x)\n", (unsigned)handle);
            retry = pal_now_ns() + 5000000000ull;
            return 0;
        }
    }
    OrbisPadData data = {0};
    int rc = scePadReadState(handle, &data);
    if (rc < 0 && (uint32_t)rc != ORBIS_PAD_ERROR_DEVICE_NOT_CONNECTED) {
        rt_log("pad: read failed (%#x), reopening\n", (unsigned)rc);
        scePadClose(handle);
        handle = -1;
        retry = pal_now_ns() + 1000000000ull;
        return 0;
    }
    int active = rc >= 0 && data.connected;
    if (active != connected) {
        connected = active;
        rt_log("pad: %s\n", active ? "connected" : "disconnected");
    }
    if (!active) return 0;
    axes[0] = axis(data.leftStick.x);
    axes[1] = -axis(data.leftStick.y);
    axes[2] = axis(data.rightStick.x);
    axes[3] = -axis(data.rightStick.y);
    static const uint32_t bits[] = {
        ORBIS_PAD_BUTTON_CIRCLE, ORBIS_PAD_BUTTON_CROSS, ORBIS_PAD_BUTTON_TRIANGLE, ORBIS_PAD_BUTTON_SQUARE,
        ORBIS_PAD_BUTTON_L3, ORBIS_PAD_BUTTON_R3, ORBIS_PAD_BUTTON_L1, ORBIS_PAD_BUTTON_R1,
        ORBIS_PAD_BUTTON_L2, ORBIS_PAD_BUTTON_R2, ORBIS_PAD_BUTTON_OPTIONS, ORBIS_PAD_BUTTON_TOUCH_PAD,
        ORBIS_PAD_BUTTON_LEFT, ORBIS_PAD_BUTTON_UP, ORBIS_PAD_BUTTON_RIGHT, ORBIS_PAD_BUTTON_DOWN
    };
    uint32_t result = 0;
    for (unsigned i = 0; i < 16; i++) if (data.buttons & bits[i]) result |= 1u << i;
    // The first changes, to tell a pad that is not read from buttons the title ignores.
    static uint32_t last, changes;
    if (result != last && changes < 32) {
        changes++;
        rt_log("pad: buttons %#06x (pad %#010x)\n", result, data.buttons);
    }
    last = result;
    return result;
}
#else
uint32_t pal_pad_read(int32_t axes[4]) {
    memset(axes, 0, 4 * sizeof(*axes));
    return 0;
}
#endif

#ifdef THESEUS_PAL_ORBIS_APP
#include "pcm.h"
#include <orbis/AudioOut.h>
#include <pthread.h>
#include <stdlib.h>

static pthread_mutex_t audio_lock = PTHREAD_MUTEX_INITIALIZER;
static Pcm *streams;
static int audio_once, port = -1;

static void *play(void *unused) {
    (void)unused;
    int16_t samples[PCM_BLOCK * 2];
    int heard = 0;
    // Every ten seconds, per stream: blocks it ran short in (its source fell behind), and its
    // fewest queued frames.
    uint32_t blocks = 0;
    uint64_t report = pal_now_ns() + 10000000000ull;
    for (;;) {
        pthread_mutex_lock(&audio_lock);
        for (Pcm *s = streams; s; s = s->next) {
            uint32_t need = (uint32_t)(((uint64_t)PCM_BLOCK * s->rate + s->phase) / PCM_RATE) + 1;
            if (s->count < s->low) s->low = s->count;
            if (s->count < need) s->short_blocks++;
        }
        pcm_mix(streams, samples, PCM_BLOCK);
        blocks++;
        if (pal_now_ns() >= report) {
            for (Pcm *s = streams; s; s = s->next) {
                rt_log("audio: %u Hz stream short in %u of %u blocks in 10 s, fewest queued %u frames\n", s->rate,
                       s->short_blocks, blocks, s->low);
                s->short_blocks = 0;
                s->low = UINT32_MAX;
            }
            blocks = 0;
            report += 10000000000ull;
        }
        pthread_mutex_unlock(&audio_lock);
        // AudioOut paces the device thread. Producers never wait for the device.
        int rc = sceAudioOutOutput(port, samples);
        if (rc < 0) rt_fatal("audio: output failed (%#x)", (unsigned)rc);
        if (!heard) {
            for (unsigned i = 0; i < PCM_BLOCK * 2; i++) {
                if (!samples[i]) continue;
                heard = 1;
                rt_log("audio: first non-silent block submitted\n");
                break;
            }
        }
    }
}

static void audio_init(void) {
    int rc = sceAudioOutInit();
    if (rc < 0 && (uint32_t)rc != ORBIS_AUDIO_OUT_ERROR_ALREADY_INIT) {
        rt_log("audio: init failed (%#x), using timed sink\n", (unsigned)rc);
        return;
    }
    port = sceAudioOutOpen(ORBIS_USER_SERVICE_USER_ID_SYSTEM, ORBIS_AUDIO_OUT_PORT_TYPE_MAIN, 0,
                           PCM_BLOCK, PCM_RATE, ORBIS_AUDIO_OUT_PARAM_FORMAT_S16_STEREO);
    if (port < 0) {
        rt_log("audio: open failed (%#x), using timed sink\n", (unsigned)port);
        return;
    }
    pthread_t thread;
    int e = pthread_create(&thread, NULL, play, NULL);
    if (e) rt_fatal("audio: cannot start device thread (%d)", e);
    pthread_detach(thread);
    rt_log("audio: AudioOut stereo at 48000 Hz\n");
}

void *pal_audio_open(uint32_t rate, uint32_t channels) {
    if ((rate != 32000 && rate != PCM_RATE) || (channels != 1 && channels != 2 && channels != 6)) {
        rt_log("audio: unsupported %u Hz, %u channels, using timed sink\n", rate, channels);
        return NULL;
    }
    rt_once(&audio_once, audio_init);
    if (port < 0) return NULL;
    Pcm *s = calloc(1, sizeof *s);
    if (!s) rt_fatal("audio: cannot allocate PCM queue");
    s->rate = rate;
    s->channels = channels;
    s->low = UINT32_MAX;
    pthread_mutex_lock(&audio_lock);
    s->next = streams;
    streams = s;
    pthread_mutex_unlock(&audio_lock);
    return s;
}

void pal_audio_put(void *stream, const int16_t *samples, uint32_t frames, uint32_t channels) {
    Pcm *s = stream;
    if (s->channels != channels) rt_fatal("audio: channel count changed within a stream");
    pthread_mutex_lock(&audio_lock);
    if (!pcm_push(s, samples, frames)) rt_fatal("audio: PCM queue overflow adding %u frames", frames);
    pthread_mutex_unlock(&audio_lock);
}

uint32_t pal_audio_queued(void *stream) {
    pthread_mutex_lock(&audio_lock);
    uint32_t n = ((Pcm *)stream)->count;
    pthread_mutex_unlock(&audio_lock);
    return n;
}
#else
void *pal_audio_open(uint32_t rate, uint32_t channels) { return NULL; }
void pal_audio_put(void *stream, const int16_t *samples, uint32_t frames, uint32_t channels) {
    rt_fatal("audio: no output stream");
}
uint32_t pal_audio_queued(void *stream) { rt_fatal("audio: no output stream"); }
#endif
