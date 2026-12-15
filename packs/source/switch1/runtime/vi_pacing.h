// Cross-thread observations that srv_vi.c folds into its 120-tick pacing report. Writers use
// atomics; the display thread drains them without taking a lock.
#pragma once
#include <stdint.h>

typedef struct {
    uint64_t wait_count; // blocked main-thread WaitForAddress calls
    uint64_t wait_ns_sum, wait_ns_max;
    uint64_t wait_ticks[3]; // blocked duration rounded to display ticks: 1, 2, 3+
    uint64_t wait_near_tick; // ended within 1/8 display tick of a tick boundary
    uint64_t set_interval[4], set_count; // nvnWindowSetPresentInterval requests: 0, 1, 2, 3+
    uint64_t get_interval[4], get_count; // nvnWindowGetPresentInterval results: 0, 1, 2, 3+
    uint64_t interval_changes; // actual results that differed from the previous result
    int32_t last_interval, last_set; // -1 before the first observation
} ViPacingEvents;

int vi_pacing_tick_bin(uint64_t ns, uint64_t tick_ns);
int vi_pacing_interval_bin(int32_t interval);
int vi_pacing_near_tick(uint64_t end_ns, uint64_t last_tick_ns, uint64_t tick_ns);

void vi_pacing_enable(int on);
int vi_pacing_active(void);
void vi_pacing_set_period(uint64_t tick_ns);
void vi_pacing_publish_tick(uint64_t now_ns, uint64_t tick_ns);
void vi_pacing_note_wait(uint64_t blocked_ns, uint64_t end_ns);
void vi_pacing_note_interval_set(int32_t interval);
void vi_pacing_note_interval_get(int32_t interval);
void vi_pacing_take(ViPacingEvents *out);
