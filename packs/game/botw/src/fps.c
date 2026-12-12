// Dynamic frame rate (setting fps=dynamic). The game presents every second vblank and steps its
// simulation by a fixed 1/30 s, scaled per frame by ksys::VFR's interval ratio. Here it presents
// every vblank, vi ticks at the host display's refresh rate, and the ratio is the measured frame
// time over 1/30 s. Layouts and addresses: ../README.md.
#define _GNU_SOURCE
#include "horizon.h"

#include <string.h>
#include <time.h>

enum {
    VFR_INTERVAL_OVERRIDE_ON = 0x29, // u8
    VFR_INTERVAL_OVERRIDE = 0x2c,    // u32
    VFR_NEW_RATIO = 0x30,            // f32: the ratio updateInterval applies when the interval is unchanged
    VFR_INTERVAL = 0x34,             // u32: the interval updateInterval last saw
    VFR_FRAME_TIME = 0x158,          // f32: seconds per frame at the base interval
};

// The ratio stays in this range: below it a frame-time hiccup (a stall, the first frame) would
// stop time; above it the game slows down as it does on the console rather than taking steps
// longer than its physics were tuned for.
#define MIN_RATIO 0.1f
#define MAX_RATIO 1.0f

static int dynamic(void) {
    static int on = -1;
    if (on < 0) on = !strcmp(th_game_setting("fps"), "dynamic");
    return on;
}

// ksys::frm::Framework's present-interval setter (x0 framework, w1 vblanks per frame): always 1.
void botw_set_present_interval(ThCtx *c) {
    if (!dynamic()) return;
    c->x[1] = 1;
    vi_follow_host_refresh();
}

// ksys::VFR::updateInterval(x0 this, w1 interval), once per frame: the ratio from the time since
// the last frame, and the interval it compares against set to the one it will see, so it takes
// that ratio instead of computing interval / base interval.
void botw_vfr_update_interval(ThCtx *c) {
    if (!dynamic()) return;
    uint8_t *vfr = (uint8_t *)(uintptr_t)c->x[0];
    static uint64_t last;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t now = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    uint64_t prev = __atomic_exchange_n(&last, now, __ATOMIC_RELAXED);
    float frame_time;
    memcpy(&frame_time, vfr + VFR_FRAME_TIME, 4);
    if (!prev || !(frame_time > 0)) return;
    float ratio = (float)(now - prev) * 1e-9f / frame_time;
    ratio = ratio < MIN_RATIO ? MIN_RATIO : ratio > MAX_RATIO ? MAX_RATIO : ratio;
    uint32_t interval = (uint32_t)c->x[1];
    if (vfr[VFR_INTERVAL_OVERRIDE_ON]) memcpy(&interval, vfr + VFR_INTERVAL_OVERRIDE, 4);
    memcpy(vfr + VFR_INTERVAL, &interval, 4);
    memcpy(vfr + VFR_NEW_RATIO, &ratio, 4);
}
