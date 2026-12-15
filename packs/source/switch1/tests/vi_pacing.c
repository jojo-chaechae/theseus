// Synthetic VI frame-pacing statistics tests; no lifted code, timer or GPU.
#include <stdio.h>
#include <string.h>

#include "../runtime/srv_vi.c"

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            fprintf(stderr, "vi_pacing:%d: %s\n", __LINE__, #cond);                                     \
            return 1;                                                                                   \
        }                                                                                               \
    } while (0)

enum { MS = 1000000, TICK_60 = 16666667 };

static int marker_exists;
static char marker_path[64];

void beside_image(char *out, size_t size, const char *name) { snprintf(out, size, "%s", name); }

int pal_stat(const char *path, int follow, uint64_t *size) {
    (void)follow;
    (void)size;
    snprintf(marker_path, sizeof marker_path, "%s", path);
    return marker_exists ? PAL_FILE : PAL_NONE;
}

static int test_marker(void) {
    marker_exists = 0;
    CHECK(!vi_pacing_enabled());
    CHECK(!strcmp(marker_path, "pacing.enabled"));
    marker_exists = 1;
    CHECK(vi_pacing_enabled());
    return 0;
}

static int test_60hz(void) {
    ViPacing p = {0};
    const uint64_t t0 = 1000000000ull;
    p.tick_ns = TICK_60;
    p.last_tick_ns = t0;
    for (uint64_t i = 0; i < VI_PACING_FRAMES; i++) {
        uint64_t queued = t0 + i * TICK_60;
        if (i) vi_pacing_queued(&p, TICK_60, 1);
        else vi_pacing_queued(&p, 0, 0);
        uint64_t now = queued + TICK_60;
        vi_pacing_tick(&p, now, now);
        vi_pacing_shown(&p, now, queued, 1);
        CHECK(vi_pacing_due(&p) == (i + 1 == VI_PACING_FRAMES));
    }
    CHECK(p.win.frames == 120 && p.win.shown == 120 && p.win.queued == 120);
    CHECK(p.win.tick_gaps == 120 && p.win.tick_gap[0] == 120 && !p.win.tick_gap[1] && !p.win.tick_gap[2]);
    CHECK(!p.win.late_ticks && !p.win.late_ns_sum && !p.win.missed_ticks);
    CHECK(p.win.producer_gaps == 119 && p.win.producer_gap[0] == 119 && !p.win.producer_gap[1] &&
          !p.win.producer_gap[2]);
    CHECK(p.win.producer_ns_sum == 119 * TICK_60 && p.win.producer_ns_max == TICK_60);
    CHECK(p.win.depth_n == 120 && p.win.depth_sum == 120 && p.win.depth_max == 1);
    CHECK(p.win.show_n == 120 && p.win.show_ns_sum == 120 * TICK_60 && p.win.show_ns_max == TICK_60);

    ViPacingWindow report;
    vi_pacing_flush(&p, &report);
    CHECK(!p.win.frames && p.last_tick_ns == t0 + 120 * TICK_60 && p.tick_ns == TICK_60);
    char line[768];
    vi_pacing_format(&report, line, sizeof line);
    CHECK(!strcmp(line,
                  "[vi pacing] 120 ticks: taken 120, queued 120 | tick 1/2/3+ 120/0/0, late 0 (max 0.00ms), missed 0 | "
                  "producer 1/2/3+ 119/0/0, avg 16.67ms max 16.67ms | depth avg 1.0 max 1 | "
                  "queue->dequeue avg 16.67ms max 16.67ms"));

    // The next window keeps the previous timestamps for its first intervals.
    vi_pacing_queued(&p, 2 * TICK_60, 1);
    uint64_t next = p.last_tick_ns + TICK_60;
    vi_pacing_tick(&p, next, next);
    CHECK(p.win.frames == 1 && p.win.tick_gaps == 1 && p.win.tick_gap[0] == 1);
    CHECK(p.win.queued == 1 && p.win.producer_gaps == 1 && p.win.producer_gap[1] == 1);
    CHECK(!vi_pacing_due(&p));
    return 0;
}

static int test_30hz(void) {
    ViPacing p = {0};
    const uint64_t t0 = 1000000000ull;
    p.tick_ns = TICK_60;
    p.last_tick_ns = t0;
    for (uint64_t i = 1; i <= VI_PACING_FRAMES; i++) {
        uint64_t deadline = t0 + i * TICK_60;
        if (i & 1) {
            uint64_t queued = t0 + (i - 1) * TICK_60 + TICK_60 / 4;
            vi_pacing_queued(&p, i == 1 ? 0 : 2 * TICK_60, i != 1);
            vi_pacing_tick(&p, deadline, deadline);
            vi_pacing_shown(&p, deadline, queued, 1);
        } else {
            vi_pacing_tick(&p, deadline, deadline);
        }
    }
    CHECK(p.win.frames == 120 && p.win.shown == 60 && p.win.queued == 60);
    CHECK(p.win.tick_gaps == 120 && p.win.tick_gap[0] == 120);
    CHECK(p.win.producer_gaps == 59 && p.win.producer_gap[1] == 59 && !p.win.producer_gap[0] &&
          !p.win.producer_gap[2]);
    CHECK(p.win.producer_ns_sum == 59 * 2 * TICK_60 && p.win.producer_ns_max == 2 * TICK_60);
    CHECK(!p.win.late_ticks && !p.win.missed_ticks);
    uint64_t delay = TICK_60 - TICK_60 / 4;
    CHECK(p.win.depth_n == 60 && p.win.depth_sum == 60 && p.win.depth_max == 1);
    CHECK(p.win.show_n == 60 && p.win.show_ns_sum == 60 * delay && p.win.show_ns_max == delay);

    ViPacingWindow report;
    vi_pacing_flush(&p, &report);
    char line[768];
    vi_pacing_format(&report, line, sizeof line);
    CHECK(!strcmp(line,
                  "[vi pacing] 120 ticks: taken 60, queued 60 | tick 1/2/3+ 120/0/0, late 0 (max 0.00ms), missed 0 | "
                  "producer 1/2/3+ 0/59/0, avg 33.33ms max 33.33ms | depth avg 1.0 max 1 | "
                  "queue->dequeue avg 12.50ms max 12.50ms"));
    return 0;
}

static int test_late_deadlines(void) {
    ViPacing p = {0};
    const uint64_t t0 = 1000000000ull;
    p.tick_ns = TICK_60;
    p.last_tick_ns = t0;
    uint64_t d1 = t0 + TICK_60, d2 = t0 + 2 * TICK_60, d3 = t0 + 3 * TICK_60;
    vi_pacing_tick(&p, d1, d1);
    vi_pacing_tick(&p, d2 + 5 * MS, d2);
    vi_pacing_tick(&p, d3 + 25 * MS, d3);
    CHECK(p.win.late_ticks == 2 && p.win.late_ns_sum == 30 * MS && p.win.late_ns_max == 25 * MS);
    CHECK(p.win.missed_ticks == 1);
    CHECK(p.win.tick_gaps == 3 && p.win.tick_gap[0] == 2 && p.win.tick_gap[1] == 1 && !p.win.tick_gap[2]);

    char line[768];
    vi_pacing_format(&p.win, line, sizeof line);
    CHECK(strstr(line, "late 2 (max 25.00ms), missed 1") != NULL);

    // A stall spanning two deadlines counts twice across the catch-up ticks.
    uint64_t wake = d3 + 3 * TICK_60 + MS;
    for (int i = 1; i <= 3; i++) vi_pacing_tick(&p, wake, d3 + i * TICK_60);
    CHECK(p.win.missed_ticks == 3);
    return 0;
}

static int test_tick_spacing(void) {
    ViPacing p = {0};
    const uint64_t t0 = 1000000000ull;
    p.tick_ns = TICK_60;
    p.last_tick_ns = t0;
    uint64_t times[] = {t0 + TICK_60, t0 + 3 * TICK_60, t0 + 6 * TICK_60, t0 + 7 * TICK_60};
    for (size_t i = 0; i < sizeof times / sizeof times[0]; i++) vi_pacing_tick(&p, times[i], times[i]);
    CHECK(p.win.tick_gaps == 4 && p.win.tick_gap[0] == 2 && p.win.tick_gap[1] == 1 && p.win.tick_gap[2] == 1);
    CHECK(!p.win.late_ticks && !p.win.missed_ticks);
    return 0;
}

static int test_backlog_and_3plus(void) {
    ViPacing p = {0};
    const uint64_t t0 = 1000000000ull;
    p.tick_ns = TICK_60;
    p.last_tick_ns = t0;
    vi_pacing_queued(&p, 0, 0);
    vi_pacing_queued(&p, 3 * TICK_60, 1);
    vi_pacing_queued(&p, 4 * TICK_60, 1);
    vi_pacing_queued(&p, 2 * TICK_60, 1);
    vi_pacing_queued(&p, TICK_60, 1);
    CHECK(p.win.queued == 5 && p.win.producer_gaps == 4);
    CHECK(p.win.producer_gap[0] == 1 && p.win.producer_gap[1] == 1 && p.win.producer_gap[2] == 2);
    CHECK(p.win.producer_ns_sum == 10 * TICK_60 && p.win.producer_ns_max == 4 * TICK_60);
    vi_pacing_shown(&p, t0 + 50 * MS, t0, 3);
    vi_pacing_shown(&p, t0 + 60 * MS, t0 + 55 * MS, 2);
    vi_pacing_shown(&p, t0 + 70 * MS, t0 + 65 * MS, 1);
    CHECK(p.win.shown == 3 && p.win.depth_n == 3 && p.win.depth_sum == 6 && p.win.depth_max == 3);
    CHECK(p.win.show_n == 3 && p.win.show_ns_sum == 60 * MS && p.win.show_ns_max == 50 * MS);
    return 0;
}

int main(void) {
    if (test_marker() || test_60hz() || test_30hz() || test_late_deadlines() || test_tick_spacing() ||
        test_backlog_and_3plus())
        return 1;
    puts("vi pacing tests passed");
    return 0;
}
