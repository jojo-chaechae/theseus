// "time:u" / "time:a" / "time:s": clocks and time zones. The clocks follow the host's real time;
// the only time zone is UTC (see docs/dev/debt.md).
#define _GNU_SOURCE // timegm
#include "horizon.h"

#include <string.h>
#include <time.h>

typedef struct {
    int64_t time_point; // seconds
    uint64_t source[2]; // clock source id
} SteadyPoint;

typedef struct {
    int64_t offset; // posix time = offset + steady seconds
    SteadyPoint steady;
} ClockContext;

static const uint64_t source_id[2] = {0x5468657365757354ull, 0x696d650000000001ull};

static struct {
    KObj *shmem;
    uint8_t *view;
    ClockContext user, network;
} tm;

static int64_t steady_seconds(void) { return (int64_t)(tick() / 19200000ull); }

// The lock-free pair the SDK reads (counter, then two copies of the value).
static void shm_write(uint32_t off, const void *v, uint32_t size) {
    uint32_t counter;
    memcpy(&counter, tm.view + off, 4);
    counter++;
    memcpy(tm.view + off + 8 + (counter % 2) * size, v, size);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n((uint32_t *)(tm.view + off), counter, __ATOMIC_RELAXED);
}

static void time_init(void) {
    pthread_mutex_lock(&klock);
    if (!tm.shmem) {
        void *view;
        tm.shmem = shmem_new(0x1000, &view);
        tm.view = view;
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        int64_t steady = steady_seconds();
        tm.user = (ClockContext){now.tv_sec - steady, {steady, {source_id[0], source_id[1]}}};
        tm.network = tm.user;
        SteadyPoint base = {0, {source_id[0], source_id[1]}}; // base time 0 ns: steady = uptime
        shm_write(0x00, &base, sizeof base);
        shm_write(0x38, &tm.user, sizeof tm.user);
        shm_write(0x80, &tm.network, sizeof tm.network);
        uint8_t automatic = 0;
        shm_write(0xc8, &automatic, 1);
    }
    pthread_mutex_unlock(&klock);
}

// ---- calendar (UTC) ------------------------------------------------------------------------

// A calendar time (8 bytes) and its additional info (0x18 bytes) for `t`, in UTC.
static void fill_calendar(uint8_t *ct, uint8_t *ai, int64_t t) {
    time_t tt = (time_t)t;
    struct tm g;
    gmtime_r(&tt, &g);
    int16_t year = (int16_t)(g.tm_year + 1900); // year (s16), month, day, hour, minute, second
    memcpy(ct, &year, 2);
    ct[2] = (uint8_t)(g.tm_mon + 1), ct[3] = (uint8_t)g.tm_mday, ct[4] = (uint8_t)g.tm_hour;
    ct[5] = (uint8_t)g.tm_min, ct[6] = (uint8_t)g.tm_sec;
    int32_t wd = g.tm_wday, yd = g.tm_yday; // day of week, day of year, zone name, dst, utc offset
    memcpy(ai, &wd, 4);
    memcpy(ai + 4, &yd, 4);
    memcpy(ai + 8, "UTC", 3);
}

static void out_calendar(Req *r, int64_t t) {
    uint8_t *ct = out_reserve(r, 8);
    uint8_t *ai = out_reserve(r, 0x18);
    fill_calendar(ct, ai, t);
}

// A ClockSnapshot (0xd0 bytes): both clocks' contexts and times, as calendars, and the steady clock.
static void fill_snapshot(uint8_t *b, const ClockContext *user, const ClockContext *network, uint8_t type) {
    int64_t steady = steady_seconds(), ut = user->offset + steady, nt = network->offset + steady;
    memset(b, 0, 0xd0);
    memcpy(b, user, sizeof *user);
    memcpy(b + 0x20, network, sizeof *network);
    memcpy(b + 0x40, &ut, 8);
    memcpy(b + 0x48, &nt, 8);
    fill_calendar(b + 0x50, b + 0x60, ut);
    fill_calendar(b + 0x58, b + 0x78, nt);
    SteadyPoint sp = {steady, {source_id[0], source_id[1]}};
    memcpy(b + 0x90, &sp, sizeof sp);
    memcpy(b + 0xa8, "UTC", 3);
    b[0xcc] = 0; // automatic correction
    b[0xcd] = type;
}

static int64_t calendar_to_posix(const uint8_t *ct) {
    int16_t year;
    memcpy(&year, ct, 2);
    struct tm g = {.tm_year = year - 1900, .tm_mon = ct[2] - 1, .tm_mday = ct[3],
                   .tm_hour = ct[4], .tm_min = ct[5], .tm_sec = ct[6]};
    return (int64_t)timegm(&g);
}

static void zone_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // GetDeviceLocationName
        char *name = out_reserve(r, 0x24);
        memcpy(name, "UTC", 3);
        return;
    }
    case 4: { // LoadTimeZoneRule(name) -> rule: opaque to the title, ours is UTC
        Buf b = buf_out(r, 0);
        memset((void *)b.addr, 0, b.size);
        return;
    }
    case 100: // ToCalendarTime(time, rule)
    case 101: // ToCalendarTimeWithMyRule(time)
        out_calendar(r, (int64_t)in_u64(r, 0));
        return;
    case 201: // ToPosixTime(calendar, rule) -> count, times
    case 202: { // ToPosixTimeWithMyRule(calendar)
        Buf b = buf_out(r, 0);
        int64_t t = calendar_to_posix(r->in);
        if (b.size >= 8) memcpy((void *)b.addr, &t, 8);
        out_u32(r, b.size >= 8);
        return;
    }
    }
    unknown_cmd(self, r);
}

static void steady_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // GetCurrentTimePoint
        SteadyPoint p = {steady_seconds(), {source_id[0], source_id[1]}};
        memcpy(out_reserve(r, sizeof p), &p, sizeof p);
        return;
    }
    }
    unknown_cmd(self, r);
}

static void system_clock_handle(SObj *self, Req *r) {
    ClockContext *ctx = self->state;
    switch (r->cmd) {
    case 0: // GetCurrentTime
        out_u64(r, (uint64_t)(ctx->offset + steady_seconds()));
        return;
    case 2: // GetSystemClockContext
        memcpy(out_reserve(r, sizeof *ctx), ctx, sizeof *ctx);
        return;
    }
    unknown_cmd(self, r);
}

static void static_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // GetStandardUserSystemClock
    case 4: // GetStandardLocalSystemClock
        out_object(r, sobj_new("time:ISystemClock", system_clock_handle, &tm.user));
        return;
    case 1: // GetStandardNetworkSystemClock
        out_object(r, sobj_new("time:ISystemClock", system_clock_handle, &tm.network));
        return;
    case 2: // GetStandardSteadyClock
        out_object(r, sobj_new("time:ISteadyClock", steady_handle, NULL));
        return;
    case 3: // GetTimeZoneService
        out_object(r, sobj_new("time:ITimeZoneService", zone_handle, NULL));
        return;
    case 20: // GetSharedMemoryNativeHandle
        out_copy_handle(r, handle_open(tm.shmem));
        return;
    case 100: // IsStandardUserSystemClockAutomaticCorrectionEnabled
        out_reserve(r, 1);
        return;
    case 400: { // GetClockSnapshot(type) -> snapshot
        Buf b = buf_out(r, 0);
        if (b.size < 0xd0) break;
        fill_snapshot((uint8_t *)b.addr, &tm.user, &tm.network, r->in[0]);
        return;
    }
    case 401: { // GetClockSnapshotFromSystemClockContext(type, user context, network context)
        Buf b = buf_out(r, 0), u = buf_in(r, 0), n = buf_in(r, 1);
        if (b.size < 0xd0 || u.size < sizeof(ClockContext) || n.size < sizeof(ClockContext)) break;
        fill_snapshot((uint8_t *)b.addr, (const ClockContext *)u.addr, (const ClockContext *)n.addr, r->in[0]);
        return;
    }
    }
    unknown_cmd(self, r);
}

SObj *srv_time_open(void) {
    time_init();
    return sobj_new("time", static_handle, NULL);
}
