// Pacing events from threads other than vi's display thread. They are gathered with atomics so a
// WaitForAddress return or an NVN interval call never waits on the display lock; the display thread
// drains them into the pacing window it is about to log.
#include "vi_pacing.h"

#include <stdatomic.h>
#include <string.h>

static _Atomic int active;
static _Atomic uint64_t tick_ns, last_tick_ns;
static _Atomic uint64_t wait_count, wait_ns_sum, wait_ns_max;
static _Atomic uint64_t wait_ticks[3], wait_near_tick;
static _Atomic uint64_t set_interval[4], set_count;
static _Atomic uint64_t get_interval[4], get_count;
static _Atomic uint64_t interval_changes;
static _Atomic int32_t last_interval = -1, last_set = -1;

int vi_pacing_tick_bin(uint64_t ns, uint64_t tick_ns) {
    if (!tick_ns) return 2;
    uint64_t whole = ns / tick_ns, rem = ns % tick_ns;
    uint64_t ticks = whole + (rem >= (tick_ns + 1) / 2);
    return ticks <= 1 ? 0 : ticks == 2 ? 1 : 2;
}

int vi_pacing_interval_bin(int32_t interval) {
    if (interval <= 0) return 0;
    if (interval == 1) return 1;
    if (interval == 2) return 2;
    return 3;
}

// The last published tick and the nominal tick period give the phase of a wakeup. A wait that ends
// within an eighth of a tick on either side of a boundary counts as ending near the display tick.
int vi_pacing_near_tick(uint64_t end_ns, uint64_t last_tick_ns, uint64_t tick_ns) {
    if (!last_tick_ns || !tick_ns || end_ns < last_tick_ns) return 0;
    uint64_t phase = (end_ns - last_tick_ns) % tick_ns;
    uint64_t before = tick_ns - phase;
    uint64_t distance = phase < before ? phase : before;
    return distance <= tick_ns / 8;
}

void vi_pacing_enable(int on) { atomic_store_explicit(&active, on, memory_order_release); }

int vi_pacing_active(void) { return atomic_load_explicit(&active, memory_order_acquire); }

void vi_pacing_set_period(uint64_t period_ns) {
    if (vi_pacing_active()) atomic_store_explicit(&tick_ns, period_ns, memory_order_relaxed);
}

void vi_pacing_publish_tick(uint64_t now_ns, uint64_t period_ns) {
    if (!vi_pacing_active()) return;
    atomic_store_explicit(&tick_ns, period_ns, memory_order_relaxed);
    atomic_store_explicit(&last_tick_ns, now_ns, memory_order_release);
}

static void atomic_max(_Atomic uint64_t *p, uint64_t v) {
    uint64_t old = atomic_load_explicit(p, memory_order_relaxed);
    while (v > old && !atomic_compare_exchange_weak_explicit(p, &old, v, memory_order_relaxed, memory_order_relaxed)) {
    }
}

void vi_pacing_note_wait(uint64_t blocked_ns, uint64_t end_ns) {
    if (!vi_pacing_active()) return;
    uint64_t last = atomic_load_explicit(&last_tick_ns, memory_order_acquire);
    uint64_t period = atomic_load_explicit(&tick_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&wait_count, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&wait_ns_sum, blocked_ns, memory_order_relaxed);
    atomic_max(&wait_ns_max, blocked_ns);
    atomic_fetch_add_explicit(&wait_ticks[vi_pacing_tick_bin(blocked_ns, period)], 1, memory_order_relaxed);
    if (vi_pacing_near_tick(end_ns, last, period))
        atomic_fetch_add_explicit(&wait_near_tick, 1, memory_order_relaxed);
}

void vi_pacing_note_interval_set(int32_t interval) {
    if (!vi_pacing_active()) return;
    atomic_fetch_add_explicit(&set_interval[vi_pacing_interval_bin(interval)], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&set_count, 1, memory_order_relaxed);
    atomic_store_explicit(&last_set, interval, memory_order_relaxed);
}

void vi_pacing_note_interval_get(int32_t interval) {
    if (!vi_pacing_active()) return;
    atomic_fetch_add_explicit(&get_interval[vi_pacing_interval_bin(interval)], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&get_count, 1, memory_order_relaxed);
    int32_t prev = atomic_load_explicit(&last_interval, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(&last_interval, &prev, interval, memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
    if (prev >= 0 && prev != interval) atomic_fetch_add_explicit(&interval_changes, 1, memory_order_relaxed);
}

void vi_pacing_take(ViPacingEvents *out) {
    memset(out, 0, sizeof *out);
    out->wait_count = atomic_exchange_explicit(&wait_count, 0, memory_order_relaxed);
    out->wait_ns_sum = atomic_exchange_explicit(&wait_ns_sum, 0, memory_order_relaxed);
    out->wait_ns_max = atomic_exchange_explicit(&wait_ns_max, 0, memory_order_relaxed);
    for (int i = 0; i < 3; i++) out->wait_ticks[i] = atomic_exchange_explicit(&wait_ticks[i], 0, memory_order_relaxed);
    out->wait_near_tick = atomic_exchange_explicit(&wait_near_tick, 0, memory_order_relaxed);
    for (int i = 0; i < 4; i++) {
        out->set_interval[i] = atomic_exchange_explicit(&set_interval[i], 0, memory_order_relaxed);
        out->get_interval[i] = atomic_exchange_explicit(&get_interval[i], 0, memory_order_relaxed);
    }
    out->set_count = atomic_exchange_explicit(&set_count, 0, memory_order_relaxed);
    out->get_count = atomic_exchange_explicit(&get_count, 0, memory_order_relaxed);
    out->interval_changes = atomic_exchange_explicit(&interval_changes, 0, memory_order_relaxed);
    out->last_interval = atomic_load_explicit(&last_interval, memory_order_relaxed);
    out->last_set = atomic_load_explicit(&last_set, memory_order_relaxed);
}
