// "hid": controllers. Input reaches a title through a 0x40000-byte shared memory block of ring
// buffers (LIFOs) the service appends to and the title's SDK reads. One Pro Controller is
// connected as player 1; a sampling thread appends its state to the LIFO every 4 ms. Its input is
// a gamepad or else the display window's keyboard (rt/, switch1_input: buttons and both sticks),
// a script (THESEUS_INPUT, see input_parse) and a recording (THESEUS_INPUT_REPLAY, see
// replay_load). The keyboard has no right stick.
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h> // strncasecmp
#include <time.h>

// Shared memory layout (nn::hid::detail::SharedMemoryFormat).
enum {
    SHMEM_SIZE = 0x40000,
    OFF_NPAD = 0x9a00,      // 10 entries of NPAD_ENTRY_SIZE: players 1-8, handheld, other
    NPAD_ENTRY_SIZE = 0x5000,
    OFF_NPAD_CONDITION = 0x3e200,
    LIFO_ENTRIES = 17,      // a LIFO: timestamp, entry count (17), tail, count, entries
    LIFO_HEADER = 0x20,
};

// Offsets in an npad entry (NpadInternalState).
enum {
    NP_STYLE = 0x0,
    NP_ASSIGNMENT = 0x4,
    NP_FULLKEY_COLOR = 0x8, // attribute, body, buttons
    NP_JOY_COLOR = 0x14,    // attribute, left body/buttons, right body/buttons
    NP_LIFOS = 0x28,        // fullkey, handheld, joy dual, left, right, palma, system ext
    NP_SIXAXIS = 0x1758,    // six LIFOs of 0x708
    NP_DEVICE_TYPE = 0x4188,
    NP_SYSTEM_PROPERTIES = 0x4190,
    NP_BATTERY = 0x419c,    // dual, left, right
    NP_FOOTER_TYPE = 0x41ac,
    NP_GC_TRIGGER = 0x4228,
    NP_SIXAXIS_PROPERTIES = 0x43f0,
    GENERIC_STATE = 0x28,   // sampling number, buttons, left stick, right stick, attributes, pad
    SIXAXIS_STATE = 0x60,
    GC_TRIGGER_STATE = 0x10,
};

enum { STYLE_FULLKEY = 1, COLOR_OK = 0, COLOR_NONE = 2, BATTERY_FULL = 4, FOOTER_PRO = 12 };

static struct {
    pthread_mutex_t lock;
    KObj *shmem;
    uint8_t *view;
    uint32_t supported_styles;
    int connected;            // player 1's Pro Controller
    KObj *style_event[10];    // per npad: its style set changed
    uint64_t sampling;
    int hold_type, handheld_mode, vibration_permitted;
    float vibration[2][4]; // player 1's left and right actuators: amplitude and frequency, low and high
} hid = {.lock = PTHREAD_MUTEX_INITIALIZER, .supported_styles = 0xffffffff, .hold_type = 1, .vibration_permitted = 1,
           .vibration = {{0, 160, 0, 320}, {0, 160, 0, 320}}};

// Scripted input: THESEUS_INPUT is a list of presses "<seconds>:<button>[+<button>...][*<hold>]"
// separated by spaces, each held for PRESS_MS (or <hold> seconds) from that many seconds after hid
// starts. Buttons are named as on the controller (nn::hid::NpadButton bits); sleft, sup, sright and
// sdown push the left stick all the way (and set its direction bits, as the controller does).
// "<seconds>:exit" ends the process at that time instead (pal_exit(0)), so a timed run on a console
// ends cleanly rather than being killed. "<seconds>:dump" logs what every guest thread waits for
// (kernel.c dump_waits) at that time.
enum { PRESS_MS = 100, MAX_PRESSES = 256, MAX_DUMPS = 8, STICK_BITS = 16, STICK_MAX = 0x7fff };
static struct {
    uint64_t at_ms[MAX_PRESSES];
    uint64_t hold_ms[MAX_PRESSES];
    uint64_t buttons[MAX_PRESSES];
    int n;
    uint64_t start;   // pal_now_ns
    uint64_t exit_ms; // when "exit" is due; UINT64_MAX for never
    uint64_t dump_ms[MAX_DUMPS];
    int ndumps, dumps_done;
} input = {.exit_ms = UINT64_MAX};

static uint64_t button_bit(const char *name, size_t len) {
    static const char *const names[] = {"a", "b", "x", "y", "lstick", "rstick", "l", "r",
                                        "zl", "zr", "plus", "minus", "left", "up", "right", "down",
                                        "sleft", "sup", "sright", "sdown"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (strlen(names[i]) == len && strncasecmp(names[i], name, len) == 0) return 1ull << i;
    rt_fatal("switch1: hid: THESEUS_INPUT names a button \"%.*s\" that does not exist", (int)len, name);
}

static void input_parse(void) {
    char buf[4096];
    const char *s = getenv("THESEUS_INPUT");
    if (!s) {
        char path[512];
        beside_image(path, sizeof path, "input.txt");
        FILE *f = fopen(path, "r");
        if (f) {
            size_t n = fread(buf, 1, sizeof buf - 1, f);
            fclose(f);
            buf[n] = '\0';
            for (size_t i = 0; i < n; i++)
                if (buf[i] == '\r' || buf[i] == '\n' || buf[i] == '\t') buf[i] = ' ';
            s = buf;
        }
    }
    input.start = pal_now_ns();
    if (!s) return;
    while (*s) {
        if (*s == ' ') {
            s++;
            continue;
        }
        char *end;
        double at = strtod(s, &end);
        if (end == s || *end != ':' || at < 0) rt_fatal("switch1: hid: THESEUS_INPUT: expected <seconds>:<buttons> at \"%s\"", s);
        if (input.n == MAX_PRESSES) rt_fatal("switch1: hid: THESEUS_INPUT has more than %d presses", MAX_PRESSES);
        s = end + 1;
        if (strncasecmp(s, "exit", 4) == 0 && (s[4] == ' ' || !s[4])) {
            input.exit_ms = (uint64_t)(at * 1000);
            s += 4;
            continue;
        }
        if (strncasecmp(s, "dump", 4) == 0 && (s[4] == ' ' || !s[4])) {
            if (input.ndumps == MAX_DUMPS) rt_fatal("switch1: hid: THESEUS_INPUT has more than %d dumps", MAX_DUMPS);
            input.dump_ms[input.ndumps++] = (uint64_t)(at * 1000);
            s += 4;
            continue;
        }
        uint64_t buttons = 0;
        for (;;) {
            size_t len = strcspn(s, "+ *");
            buttons |= button_bit(s, len);
            s += len;
            if (*s != '+') break;
            s++;
        }
        double hold = PRESS_MS / 1000.0;
        if (*s == '*') {
            hold = strtod(s + 1, &end);
            if (end == s + 1 || hold <= 0) rt_fatal("switch1: hid: THESEUS_INPUT: expected a hold in seconds at \"%s\"", s);
            s = end;
        }
        input.hold_ms[input.n] = (uint64_t)(hold * 1000);
        input.at_ms[input.n] = (uint64_t)(at * 1000);
        input.buttons[input.n++] = buttons;
    }
}

static uint64_t input_buttons(void) {
    uint64_t ms = (pal_now_ns() - input.start) / 1000000;
    while (input.dumps_done < input.ndumps && ms >= input.dump_ms[input.dumps_done]) {
        fprintf(stderr, "switch1: hid: THESEUS_INPUT: dump at %.1f s\n", ms / 1000.0);
        dump_waits(0);
        input.dumps_done++;
    }
    if (ms >= input.exit_ms) {
        fprintf(stderr, "switch1: hid: THESEUS_INPUT: exit at %.1f s\n", ms / 1000.0);
        pal_exit(0);
    }
    uint64_t b = 0;
    for (int i = 0; i < input.n; i++)
        if (ms >= input.at_ms[i] && ms < input.at_ms[i] + input.hold_ms[i]) b |= input.buttons[i];
    return b;
}

// Recorded input. THESEUS_INPUT_RECORD=<file> writes a line "<frame> <buttons> <lx> <ly> <rx> <ry>"
// (buttons in hex, the NpadButton bits; sticks -0x7fff..0x7fff) whenever the state the title is
// given changes, <frame> being how many frames it had queued to vi then (vi_frames).
// THESEUS_INPUT_REPLAY=<file> gives the title those states again at those frames, the live
// controller and THESEUS_INPUT adding to them. The clock is frames, not time, so a run that is
// slower or faster than the recorded one (shaders compiled or cached) sees its input at the same
// point in the game; the title is not deterministic, so a long replay can still drift. Each state
// is kept for at least one frame, so a press shorter than a frame is not lost.
typedef struct {
    uint64_t frame, buttons;
    int32_t stick[4];
} Recorded;

static struct {
    FILE *out;
    Recorded last;
    int any;
    Recorded *in;
    size_t n, next;
    uint64_t applied_at; // the frame the latest replayed state was first given at
} rec;

static int recorded_parse(const char *line, Recorded *r) {
    unsigned long long frame, buttons;
    long v[4];
    char extra;
    if (sscanf(line, "%llu %llx %ld %ld %ld %ld %c", &frame, &buttons, &v[0], &v[1], &v[2], &v[3], &extra) != 6) return 0;
    r->frame = frame;
    r->buttons = buttons;
    for (int i = 0; i < 4; i++) {
        if (v[i] < -STICK_MAX || v[i] > STICK_MAX) return 0;
        r->stick[i] = (int32_t)v[i];
    }
    return 1;
}

static void replay_load(void) {
    const char *path = getenv("THESEUS_INPUT_REPLAY");
    if (path) {
        FILE *f = fopen(path, "r");
        if (!f) rt_fatal("switch1: hid: cannot open THESEUS_INPUT_REPLAY %s", path);
        size_t cap = 0;
        char line[256];
        for (int no = 1; fgets(line, sizeof line, f); no++) {
            if (line[0] == '#' || line[0] == '\n') continue;
            if (rec.n == cap) {
                cap = cap ? cap * 2 : 1024;
                rec.in = realloc(rec.in, cap * sizeof *rec.in);
                if (!rec.in) rt_fatal("switch1: hid: out of memory reading THESEUS_INPUT_REPLAY");
            }
            if (!recorded_parse(line, &rec.in[rec.n]) || (rec.n && rec.in[rec.n].frame < rec.in[rec.n - 1].frame))
                rt_fatal("switch1: hid: THESEUS_INPUT_REPLAY %s line %d is not \"<frame> <buttons> <lx> <ly> <rx> <ry>\" "
                         "with frames in order: %s", path, no, line);
            rec.n++;
        }
        fclose(f);
    }
    path = getenv("THESEUS_INPUT_RECORD");
    if (path) {
        rec.out = fopen(path, "w");
        if (!rec.out) rt_fatal("switch1: hid: cannot create THESEUS_INPUT_RECORD %s", path);
        fprintf(rec.out, "# frame buttons lx ly rx ry\n");
        fflush(rec.out);
    }
}

// The recorded state for now, or NULL before the first.
static const Recorded *replay_state(uint64_t frame) {
    while (rec.next < rec.n && rec.in[rec.next].frame <= frame && (rec.next == 0 || frame > rec.applied_at)) {
        rec.next++;
        rec.applied_at = frame;
    }
    return rec.next ? &rec.in[rec.next - 1] : NULL;
}

static void record(uint64_t frame, uint64_t buttons, const int32_t stick[4]) {
    if (!rec.out) return;
    if (rec.any && rec.last.buttons == buttons && memcmp(rec.last.stick, stick, sizeof rec.last.stick) == 0) return;
    rec.any = 1;
    rec.last.buttons = buttons;
    memcpy(rec.last.stick, stick, sizeof rec.last.stick);
    if (fprintf(rec.out, "%llu %llx %d %d %d %d\n", (unsigned long long)frame, (unsigned long long)buttons, stick[0], stick[1],
                stick[2], stick[3]) < 0 || fflush(rec.out) != 0)
        rt_fatal("switch1: hid: cannot write THESEUS_INPUT_RECORD");
}

// Writes go through shmem_store, which copies them to the title's mapping when it is not shared.
static void w8(uint64_t off, uint8_t v) { shmem_store(hid.shmem, off, &v, 1); }
static void w32(uint64_t off, uint32_t v) { shmem_store(hid.shmem, off, &v, 4); }
static void w64(uint64_t off, uint64_t v) { shmem_store(hid.shmem, off, &v, 8); }

static void lifo_init(uint64_t off) { w64(off + 8, LIFO_ENTRIES); }

// Appends a state (whose first field is its sampling number) to a LIFO.
static void lifo_push(uint64_t off, const void *state, uint32_t size, uint64_t sampling) {
    uint64_t tail, count;
    memcpy(&tail, hid.view + off + 0x10, 8);
    memcpy(&count, hid.view + off + 0x18, 8);
    uint64_t next = (tail + 1) % LIFO_ENTRIES, e = off + LIFO_HEADER + next * (8 + size);
    shmem_store(hid.shmem, e + 8, state, size);
    w64(e, sampling << 1);
    w64(off, tick());
    if (count < LIFO_ENTRIES - 1) w64(off + 0x18, count + 1);
    w64(off + 0x10, next);
}

static int npad_index(uint32_t id) {
    if (id < 8) return (int)id;
    if (id == 0x20) return 8;
    if (id == 0x10) return 9;
    rt_fatal("switch1: hid: npad id %#x is not valid", id);
}

static void layout_init(void) {
    for (int i = 0; i < 10; i++) {
        uint64_t n = OFF_NPAD + (uint64_t)i * NPAD_ENTRY_SIZE;
        w32(n + NP_FULLKEY_COLOR, COLOR_NONE);
        w32(n + NP_JOY_COLOR, COLOR_NONE);
        for (int l = 0; l < 7; l++) lifo_init(n + NP_LIFOS + (uint64_t)l * (LIFO_HEADER + LIFO_ENTRIES * (8 + GENERIC_STATE)));
        for (int l = 0; l < 6; l++) lifo_init(n + NP_SIXAXIS + (uint64_t)l * (LIFO_HEADER + LIFO_ENTRIES * (8 + SIXAXIS_STATE)));
        lifo_init(n + NP_GC_TRIGGER);
    }
    // Debug pad, touch screen, mouse, keyboard, home, sleep and capture buttons, gesture.
    static const uint32_t others[] = {0x0, 0x400, 0x3400, 0x3800, 0x4c00, 0x4e00, 0x5000, 0x3ba00, 0x3dc00};
    for (size_t i = 0; i < sizeof others / sizeof others[0]; i++) lifo_init(others[i]);
    // NpadCondition: initialized, horizontal hold, valid.
    w32(OFF_NPAD_CONDITION + 4, 1);
    w32(OFF_NPAD_CONDITION + 8, 1);
    w32(OFF_NPAD_CONDITION + 12, 1);
}

// With hid.lock held.
static void connect_player1(void) {
    if (hid.connected) return;
    if (!(hid.supported_styles & STYLE_FULLKEY))
        rt_fatal("switch1: hid: the title does not support a Pro Controller (supported styles %#x)", hid.supported_styles);
    uint64_t n = OFF_NPAD;
    w32(n + NP_ASSIGNMENT, 0);
    static const uint8_t body[4] = {0x2d, 0x2d, 0x2d, 0xff}, buttons[4] = {0xe6, 0xe6, 0xe6, 0xff};
    w32(n + NP_FULLKEY_COLOR, COLOR_OK);
    shmem_store(hid.shmem, n + NP_FULLKEY_COLOR + 4, body, 4);
    shmem_store(hid.shmem, n + NP_FULLKEY_COLOR + 8, buttons, 4);
    w32(n + NP_DEVICE_TYPE, 1);                          // fullkey
    w64(n + NP_SYSTEM_PROPERTIES, 1u << 11 | 1u << 13 | 1u << 14); // vertical, uses + and -
    w32(n + NP_BATTERY, BATTERY_FULL);
    w8(n + NP_FOOTER_TYPE, FOOTER_PRO);
    w8(n + NP_SIXAXIS_PROPERTIES, 1); // newly assigned
    w32(n + NP_STYLE, STYLE_FULLKEY);
    hid.connected = 1;
    pthread_mutex_lock(&klock);
    if (hid.style_event[0]) event_signal(hid.style_event[0]);
    pthread_mutex_unlock(&klock);
}

static void *sampler(void *arg) {
    (void)arg;
    // Latch live button edges until two presented frames pass so brief taps survive slow frames
    // whose period exceeds the 17-entry (68 ms) LIFO window.
    uint64_t prev_live = 0, latched = 0, latch_until = 0;
    for (;;) {
        pthread_mutex_lock(&hid.lock);
        if (hid.connected) {
            uint64_t s = ++hid.sampling;
            uint8_t st[GENERIC_STATE] = {0};
            memcpy(st, &s, 8);
            int32_t stick[4];
            uint64_t scripted = input_buttons();
            uint64_t live = switch1_input(stick);
            // A script drives the pad alone: a held live button would swallow its presses' edges.
            if (input.n && live) {
                static int told;
                if (!told++) rt_log("theseus: switch1: hid: live buttons %#llx ignored under THESEUS_INPUT\n", (unsigned long long)live);
                live = 0;
                memset(stick, 0, sizeof stick);
            }
            uint64_t frame = vi_frames();
            uint64_t rising = live & ~prev_live;
            prev_live = live;
            if (rising) {
                latched |= rising;
                latch_until = frame + 2;
            }
            if (frame >= latch_until) latched = 0;
            uint64_t buttons = scripted | live | latched;
            if (scripted >> STICK_BITS & 0xf) {
                stick[0] = (scripted >> (STICK_BITS + 2) & 1 ? STICK_MAX : 0) - (scripted >> STICK_BITS & 1 ? STICK_MAX : 0);
                stick[1] = (scripted >> (STICK_BITS + 1) & 1 ? STICK_MAX : 0) - (scripted >> (STICK_BITS + 3) & 1 ? STICK_MAX : 0);
            }
            const Recorded *r = replay_state(frame);
            if (r) {
                buttons |= r->buttons;
                for (int i = 0; i < 4; i++)
                    if (!stick[i]) stick[i] = r->stick[i];
            }
            record(frame, buttons, stick);
            memcpy(st + 8, &buttons, 8);
            memcpy(st + 16, stick, 16);
            uint32_t attributes = 1 | 2; // connected, wired
            memcpy(st + 0x20, &attributes, 4);
            lifo_push(OFF_NPAD + NP_LIFOS, st, GENERIC_STATE, s);
            uint8_t six[SIXAXIS_STATE] = {0};
            memcpy(six + 8, &s, 8);
            float one = 1.0f; // at rest, facing up: orientation is the identity
            memcpy(six + 0x34, &one, 4);
            memcpy(six + 0x44, &one, 4);
            memcpy(six + 0x54, &one, 4);
            lifo_push(OFF_NPAD + NP_SIXAXIS, six, SIXAXIS_STATE, s);
        }
        pthread_mutex_unlock(&hid.lock);
        pal_sleep_ns(4000000);
    }
    return NULL;
}

static void hid_init(void) {
    pthread_mutex_lock(&hid.lock);
    if (!hid.shmem) {
        void *view;
        hid.shmem = shmem_new(SHMEM_SIZE, &view);
        hid.view = view;
        layout_init();
        input_parse();
        replay_load();
        pthread_t t;
        if (pthread_create(&t, NULL, sampler, NULL) != 0) rt_fatal("switch1: hid: cannot start the sampling thread");
        pthread_detach(t);
    }
    pthread_mutex_unlock(&hid.lock);
}

static void resource_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // GetSharedMemoryHandle
        out_copy_handle(r, handle_open(hid.shmem));
        return;
    }
    unknown_cmd(self, r);
}

// Vibration. A device handle (VibrationDeviceHandle) is the npad style index (3: Pro
// Controller), the npad id, the actuator (0 left, 1 right) and a pad byte. Values are kept so
// GetActualVibrationValue reads them back; nothing vibrates.
enum { STYLE_INDEX_FULLKEY = 3, VIBRATION_VALUE = 16 };

static int vibration_actuator(uint32_t handle) {
    uint32_t style = handle & 0xff, id = handle >> 8 & 0xff, actuator = handle >> 16 & 0xff;
    if (style != STYLE_INDEX_FULLKEY || id != 0 || actuator > 1)
        rt_fatal("switch1: hid: vibration device %#x is not player 1's Pro Controller", handle);
    return (int)actuator;
}

static void set_vibration(uint32_t handle, const void *value) {
    int a = vibration_actuator(handle);
    pthread_mutex_lock(&hid.lock);
    memcpy(hid.vibration[a], value, VIBRATION_VALUE);
    pthread_mutex_unlock(&hid.lock);
}

static void vibration_list_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // ActivateVibrationDevice(handle)
        vibration_actuator(in_u32(r, 0));
        return;
    }
    unknown_cmd(self, r);
}

static void hid_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // CreateAppletResource(aruid)
        hid_init();
        out_object(r, sobj_new("hid:IAppletResource", resource_handle, NULL));
        return;
    case 1:   // ActivateDebugPad
    case 11:  // ActivateTouchScreen
    case 21:  // ActivateMouse
    case 31:  // ActivateKeyboard
    case 66:  // StartSixAxisSensor
    case 67:  // StopSixAxisSensor
    case 79:  // SetGyroscopeZeroDriftMode
    case 91:  // ActivateGesture
    case 103: // ActivateNpad
    case 104: // DeactivateNpad
    case 107: // DisconnectNpad(npad id, aruid): the pad is the host's
    case 109: // ActivateNpadWithRevision
    case 122: // SetNpadJoyAssignmentModeSingleByDefault
    case 123: // SetNpadJoyAssignmentModeSingle
    case 124: // SetNpadJoyAssignmentModeDual: a Pro Controller has no Joy-Con to assign
    case 1000: // SetNpadCommunicationMode
    case 300:  // ActivateConsoleSixAxisSensor
    case 301:  // StartConsoleSixAxisSensor
    case 302:  // StopConsoleSixAxisSensor
    case 303:  // ActivateSevenSixAxisSensor
    case 304:  // StartSevenSixAxisSensor
    case 305:  // StopSevenSixAxisSensor
    case 306:  // InitializeSevenSixAxisSensor(two transfer memories): there is no sensor to feed
    case 307:  // FinalizeSevenSixAxisSensor
    case 308:  // SetSevenSixAxisSensorFusionStrength
    case 310:  // ResetSevenSixAxisSensorTimestamp
        return;
    case 82: // IsSixAxisSensorAtRest
        out_u32(r, 1);
        return;
    case 100: // SetSupportedNpadStyleSet(styles, aruid)
        pthread_mutex_lock(&hid.lock);
        hid.supported_styles = in_u32(r, 0);
        pthread_mutex_unlock(&hid.lock);
        return;
    case 101: // GetSupportedNpadStyleSet
        out_u32(r, hid.supported_styles);
        return;
    case 102: { // SetSupportedNpadIdType(aruid) ids: connect player 1 if the title takes it
        Buf b = buf_in(r, 0);
        int player1 = 0;
        for (uint64_t i = 0; i + 4 <= b.size; i += 4)
            if (*(const uint32_t *)(b.addr + i) == 0) player1 = 1;
        if (!player1) rt_fatal("switch1: hid: the title does not accept player 1");
        hid_init();
        pthread_mutex_lock(&hid.lock);
        connect_player1();
        pthread_mutex_unlock(&hid.lock);
        return;
    }
    case 106: { // AcquireNpadStyleSetUpdateEventHandle(npad id, aruid, unknown)
        int i = npad_index(in_u32(r, 0));
        pthread_mutex_lock(&klock);
        if (!hid.style_event[i]) {
            hid.style_event[i] = event_new("hid style set");
            // A controller connected before the title asked for the event: it is told now.
            if (i == 0 && hid.connected) event_signal(hid.style_event[i]);
        }
        KObj *e = hid.style_event[i];
        pthread_mutex_unlock(&klock);
        out_copy_handle(r, handle_open(e));
        return;
    }
    case 108: { // GetPlayerLedPattern(npad id): one LED per player number
        uint32_t id = in_u32(r, 0);
        static const uint64_t leds[8] = {0x1, 0x3, 0x7, 0xf, 0x9, 0x5, 0xd, 0x6};
        out_u64(r, id < 8 ? leds[id] : 0);
        return;
    }
    case 120: // SetNpadJoyHoldType(aruid, hold type)
        hid.hold_type = (int)in_u64(r, 8);
        w32(OFF_NPAD_CONDITION + 8, (uint32_t)hid.hold_type);
        return;
    case 121: // GetNpadJoyHoldType
        out_u64(r, (uint64_t)hid.hold_type);
        return;
    case 128: // SetNpadHandheldActivationMode
        hid.handheld_mode = (int)in_u64(r, 8);
        return;
    case 129: // GetNpadHandheldActivationMode
        out_u64(r, (uint64_t)hid.handheld_mode);
        return;
    case 200: { // GetVibrationDeviceInfo(handle) -> type (1: linear resonant actuator), position
        int a = vibration_actuator(in_u32(r, 0));
        out_u32(r, 1);
        out_u32(r, (uint32_t)a + 1); // left 1, right 2
        return;
    }
    case 201: // SendVibrationValue(handle, value, -, aruid)
        set_vibration(in_u32(r, 0), r->in + 4);
        return;
    case 202: { // GetActualVibrationValue(handle, -, aruid)
        int a = vibration_actuator(in_u32(r, 0));
        pthread_mutex_lock(&hid.lock);
        memcpy(out_reserve(r, VIBRATION_VALUE), hid.vibration[a], VIBRATION_VALUE);
        pthread_mutex_unlock(&hid.lock);
        return;
    }
    case 203: // CreateActiveVibrationDeviceList
        out_object(r, sobj_new("hid:IActiveVibrationDeviceList", vibration_list_handle, NULL));
        return;
    case 206: { // SendVibrationValues(aruid) A handles, A values
        Buf h = buf_in(r, 0), v = buf_in(r, 1);
        if (h.size / 4 != v.size / VIBRATION_VALUE)
            rt_fatal("switch1: hid: %llu vibration handles for %llu values", (unsigned long long)(h.size / 4),
                     (unsigned long long)(v.size / VIBRATION_VALUE));
        for (uint64_t i = 0; i < h.size / 4; i++)
            set_vibration(((const uint32_t *)h.addr)[i], (const uint8_t *)v.addr + i * VIBRATION_VALUE);
        return;
    }
    case 211: // IsVibrationDeviceMounted(handle, -, aruid)
        vibration_actuator(in_u32(r, 0));
        out_u32(r, 1);
        return;
    case 204: // PermitVibration
        hid.vibration_permitted = r->in[0];
        return;
    case 205: // IsVibrationPermitted
        out_u32(r, (uint32_t)hid.vibration_permitted);
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_hid_open(void) { return sobj_new("hid", hid_handle, NULL); }
