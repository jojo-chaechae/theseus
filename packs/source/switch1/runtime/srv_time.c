// "time:u" / "time:a" / "time:s": clocks and time zones. The clocks follow the host's real time;
// the only time zone is UTC (see docs/dev/debt.md).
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
    shmem_store(tm.shmem, off + 8 + (counter % 2) * size, v, size);
    shmem_store(tm.shmem, off, &counter, 4);
}

static void time_init(void) {
    pthread_mutex_lock(&klock);
    if (!tm.shmem) {
        void *view;
        tm.shmem = shmem_new(0x1000, &view);
        tm.view = view;
        int64_t now = (int64_t)(pal_realtime_ns() / 1000000000u);
        int64_t steady = steady_seconds();
        tm.user = (ClockContext){now - steady, {steady, {source_id[0], source_id[1]}}};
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

// Days since 1970-01-01 of a date in the proleptic Gregorian calendar (month 1-12), and back
// (H. Hinnant's algorithms); computed here as not every host's C library has timegm and gmtime_r.
static int64_t days_from_civil(int64_t y, int64_t m, int64_t d) {
    y -= m <= 2;
    int64_t era = (y >= 0 ? y : y - 399) / 400, yoe = y - era * 400;
    int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
}

static void civil_from_days(int64_t z, int64_t *y, int64_t *m, int64_t *d) {
    z += 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097, doe = z - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365, doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int64_t mp = (5 * doy + 2) / 153;
    *d = doy - (153 * mp + 2) / 5 + 1;
    *m = mp < 10 ? mp + 3 : mp - 9;
    *y = yoe + era * 400 + (*m <= 2);
}

static int64_t floor_div(int64_t a, int64_t b) { return a / b - (a % b < 0); }

// A calendar time (8 bytes) and its additional info (0x18 bytes) for `t`, in UTC.
static void fill_calendar(uint8_t *ct, uint8_t *ai, int64_t t) {
    int64_t days = floor_div(t, 86400), secs = t - days * 86400, y, m, d;
    civil_from_days(days, &y, &m, &d);
    int16_t year = (int16_t)y; // year (s16), month, day, hour, minute, second
    memcpy(ct, &year, 2);
    ct[2] = (uint8_t)m, ct[3] = (uint8_t)d, ct[4] = (uint8_t)(secs / 3600);
    ct[5] = (uint8_t)(secs / 60 % 60), ct[6] = (uint8_t)(secs % 60);
    // day of week (0: Sunday; 1970-01-01 was a Thursday), day of year, zone name, dst, utc offset
    int32_t wd = (int32_t)(days + 4 - floor_div(days + 4, 7) * 7), yd = (int32_t)(days - days_from_civil(y, 1, 1));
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
    // As timegm: a month out of 1-12 moves the year; days, hours, minutes and seconds count on.
    int64_t m0 = (int64_t)ct[2] - 1, y = year + floor_div(m0, 12), m = m0 - floor_div(m0, 12) * 12 + 1;
    return (days_from_civil(y, m, 1) + ct[3] - 1) * 86400 + ct[4] * 3600 + ct[5] * 60 + ct[6];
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
