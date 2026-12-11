// "appletOE": the applet manager as an application sees it. One application, always in focus,
// in handheld mode; settings that only matter to the system (screenshots, sleep, recording)
// are accepted and dropped (see docs/dev/debt.md).
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define RC_NO_DATA_IN_CHANNEL 0x480 // am 2
#define RC_NO_MESSAGES 0x680        // am 3

enum { MSG_FOCUS_STATE_CHANGED = 15, MSG_OPERATION_MODE_CHANGED = 30, MSG_PERFORMANCE_MODE_CHANGED = 31 };

// What the title sees of the console; one place to change it.
#define OPERATION_MODE 0 // handheld
#define DISPLAY_WIDTH 1280
#define DISPLAY_HEIGHT 720
#define APPLET_RESOURCE_USER_ID 0x51ull

// The account the title was started with (acc must report the same).
const uint64_t switch1_user_id[2] = {0x0123456789abcdefull, 0xfedcba9876543210ull};

static struct {
    KObj *msg_event; // signaled while a message is pending
    int focus_pending;
    int launch_param_popped;
} am;

// With klock held.
static void update_msg_event(void) {
    if (am.focus_pending) event_signal(am.msg_event);
    else event_clear(am.msg_event);
}

static uint32_t new_event_handle(int signaled) {
    KObj *e = event_new("am event");
    pthread_mutex_lock(&klock);
    if (signaled) event_signal(e);
    pthread_mutex_unlock(&klock);
    uint32_t h = handle_open(e);
    pthread_mutex_lock(&klock);
    obj_release(e); // the handle holds it
    pthread_mutex_unlock(&klock);
    return h;
}

// ---- IStorage ------------------------------------------------------------------------------

typedef struct {
    uint8_t *data;
    uint64_t size;
} Storage;

static void storage_accessor_handle(SObj *self, Req *r) {
    Storage *s = self->state;
    switch (r->cmd) {
    case 0: // GetSize
        out_u64(r, s->size);
        return;
    case 10: { // Write(offset, A buffer)
        uint64_t off = in_u64(r, 0);
        Buf b = buf_in(r, 0);
        if (off > s->size || b.size > s->size - off) {
            r->rc = 0x3ee80; // am 503: invalid offset
            return;
        }
        memcpy(s->data + off, (const void *)b.addr, b.size);
        return;
    }
    case 11: { // Read(offset) -> B buffer
        uint64_t off = in_u64(r, 0);
        Buf b = buf_out(r, 0);
        if (off > s->size || b.size > s->size - off) {
            r->rc = 0x3ee80; // am 503: invalid offset
            return;
        }
        memcpy((void *)b.addr, s->data + off, b.size);
        return;
    }
    }
    unknown_cmd(self, r);
}

static void storage_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // Open
        out_object(r, sobj_new("am:IStorageAccessor", storage_accessor_handle, self->state));
        return;
    }
    unknown_cmd(self, r);
}

// ---- library applets -----------------------------------------------------------------------
// The software keyboard answers at once with a name: the text the title started with, else
// THESEUS_TEXT, else a default (see docs/dev/debt.md). Layouts follow Eden's
// `am/frontend/applet_software_keyboard*` (THIRD_PARTY.md).

#define APPLET_SOFTWARE_KEYBOARD 0x11
#define APPLET_MODE_ALL_FOREGROUND 0
#define SWKBD_COMMON_ARGS_SIZE 0x20
#define SWKBD_CONFIG_SIZE 0x3d4 // the config every version starts with
#define SWKBD_OFF_MAX_LENGTH 940
#define SWKBD_OFF_MIN_LENGTH 944
#define SWKBD_OFF_USE_UTF8 957
#define SWKBD_OFF_INITIAL_OFFSET 960
#define SWKBD_OFF_INITIAL_LENGTH 964
#define SWKBD_OFF_USE_TEXT_CHECK 976
#define SWKBD_TEXT_SIZE 0x7d4
#define SWKBD_DEFAULT_TEXT "Theseus"

typedef struct {
    uint32_t id, mode;
    Storage in[4];
    int nin;
    Storage out; // the reply, once there is one
    int has_out;
    Storage inter_out; // the text for the title to check (use_text_check)
    int has_inter_out;
    int checking; // the text was sent to the title to check
    uint16_t text[SWKBD_TEXT_SIZE / 2];
    size_t text_len;
    int use_utf8;
    int completed;
    KObj *state_event, *out_event, *inter_event;
} LibApplet;

static void storage_keep(Storage *to, const Storage *from) {
    to->size = from->size;
    to->data = malloc(from->size ? from->size : 1);
    if (!to->data) rt_fatal("switch1: out of memory");
    memcpy(to->data, from->data, from->size);
}

// UTF-8 to UTF-16 code units; returns their count (at most `max`).
static size_t utf8_to_utf16(const char *s, uint16_t *out, size_t max) {
    size_t n = 0;
    while (*s && n < max) {
        uint32_t c = (uint8_t)*s++;
        int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
        c = more ? c & (0x3f >> more) : c;
        for (; more && (*s & 0xc0) == 0x80; more--) c = c << 6 | ((uint8_t)*s++ & 0x3f);
        if (c >= 0x10000) {
            if (n + 2 > max) break;
            c -= 0x10000;
            out[n++] = (uint16_t)(0xd800 + (c >> 10));
            out[n++] = (uint16_t)(0xdc00 + (c & 0x3ff));
        } else {
            out[n++] = (uint16_t)c;
        }
    }
    return n;
}

static size_t utf16_to_utf8(const uint16_t *s, size_t n, char *out, size_t max) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t c = s[i];
        if (c >= 0xd800 && c < 0xdc00 && i + 1 < n) c = 0x10000 + ((c - 0xd800) << 10) + (s[++i] - 0xdc00);
        int len = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
        if (o + (size_t)len > max) break;
        if (len == 1) out[o++] = (char)c;
        else {
            out[o++] = (char)((0xf00 >> len) | (c >> (6 * (len - 1))));
            for (int k = len - 2; k >= 0; k--) out[o++] = (char)(0x80 | ((c >> (6 * k)) & 0x3f));
        }
    }
    return o;
}

// The final reply: result 0 (Ok), then the text.
static void swkbd_reply(LibApplet *a) {
    uint8_t *out = calloc(1, 4 + SWKBD_TEXT_SIZE);
    if (!out) rt_fatal("switch1: out of memory");
    if (a->use_utf8) utf16_to_utf8(a->text, a->text_len, (char *)out + 4, SWKBD_TEXT_SIZE - 1);
    else memcpy(out + 4, a->text, a->text_len * 2);
    a->out = (Storage){out, 4 + SWKBD_TEXT_SIZE};
    a->has_out = 1;
}

// Returns whether the applet is done (else it waits for the title's text check).
static int swkbd_run(LibApplet *a) {
    if (a->mode != APPLET_MODE_ALL_FOREGROUND)
        rt_fatal("switch1: the software keyboard in library applet mode %u is not implemented", a->mode);
    if (a->nin < 2 || a->in[0].size < SWKBD_COMMON_ARGS_SIZE || a->in[1].size < SWKBD_CONFIG_SIZE)
        rt_fatal("switch1: the software keyboard was started without its arguments");
    const uint8_t *cfg = a->in[1].data;
    uint32_t max_len, min_len, init_off, init_len;
    memcpy(&max_len, cfg + SWKBD_OFF_MAX_LENGTH, 4);
    memcpy(&min_len, cfg + SWKBD_OFF_MIN_LENGTH, 4);
    memcpy(&init_off, cfg + SWKBD_OFF_INITIAL_OFFSET, 4);
    memcpy(&init_len, cfg + SWKBD_OFF_INITIAL_LENGTH, 4);
    int use_utf8 = cfg[SWKBD_OFF_USE_UTF8] != 0;
    int text_check = cfg[SWKBD_OFF_USE_TEXT_CHECK] != 0;

    uint16_t text[SWKBD_TEXT_SIZE / 2] = {0};
    size_t n = 0, cap = SWKBD_TEXT_SIZE / 2 - 1;
    const char *env = getenv("THESEUS_TEXT");
    if (env && *env) {
        n = utf8_to_utf16(env, text, cap);
    } else if (init_len && a->nin >= 3 && (uint64_t)init_off + 2ull * init_len <= a->in[2].size) {
        n = init_len < cap ? init_len : cap;
        memcpy(text, a->in[2].data + init_off, n * 2);
        while (n && !text[n - 1]) n--;
    }
    if (!n) n = utf8_to_utf16(SWKBD_DEFAULT_TEXT, text, cap);
    if (max_len && n > max_len) n = max_len;
    while (n < min_len && n < cap) text[n++] = 'a';
    text[n] = 0;
    fprintf(stderr, "theseus: switch1: software keyboard answers with a fixed text (THESEUS_TEXT sets it)\n");

    memcpy(a->text, text, sizeof text);
    a->text_len = n;
    a->use_utf8 = use_utf8;
    if (!text_check) {
        swkbd_reply(a);
        return 1;
    }
    // The title checks the text first: its size (bytes, with the terminator), then the text.
    uint8_t *chk = calloc(1, 8 + SWKBD_TEXT_SIZE);
    if (!chk) rt_fatal("switch1: out of memory");
    uint64_t bytes;
    if (use_utf8) bytes = utf16_to_utf8(text, n, (char *)chk + 8, SWKBD_TEXT_SIZE - 1) + 1;
    else {
        memcpy(chk + 8, text, n * 2);
        bytes = (n + 1) * 2;
    }
    memcpy(chk, &bytes, 8);
    a->inter_out = (Storage){chk, 8 + SWKBD_TEXT_SIZE};
    a->has_inter_out = 1;
    a->checking = 1;
    return 0;
}

static void lib_applet_complete(LibApplet *a) {
    pthread_mutex_lock(&klock);
    a->completed = 1;
    event_signal(a->state_event);
    if (a->has_out) event_signal(a->out_event);
    pthread_mutex_unlock(&klock);
}

static void library_applet_handle(SObj *self, Req *r) {
    LibApplet *a = self->state;
    switch (r->cmd) {
    case 0: // GetAppletStateChangedEvent
        out_copy_handle(r, handle_open(a->state_event));
        return;
    case 1: { // IsCompleted
        pthread_mutex_lock(&klock);
        *(uint8_t *)out_reserve(r, 1) = (uint8_t)a->completed;
        pthread_mutex_unlock(&klock);
        return;
    }
    case 10: // Start
        if (a->id != APPLET_SOFTWARE_KEYBOARD) rt_fatal("switch1: library applet %#x is not implemented", a->id);
        if (swkbd_run(a)) lib_applet_complete(a);
        else {
            pthread_mutex_lock(&klock);
            event_signal(a->inter_event);
            pthread_mutex_unlock(&klock);
        }
        return;
    case 20: // RequestExit
    case 25: // Terminate
        lib_applet_complete(a);
        return;
    case 30: // GetResult
    case 60: // PresetLibraryAppletGpuTimeSliceZero
        return;
    case 100: { // PushInData(IStorage)
        SObj *o = in_object(r, 0);
        if (a->nin >= 4) rt_fatal("switch1: too much data pushed to a library applet");
        storage_keep(&a->in[a->nin++], o->state);
        return;
    }
    case 101: { // PopOutData -> IStorage
        pthread_mutex_lock(&klock);
        int has = a->has_out;
        a->has_out = 0;
        event_clear(a->out_event);
        pthread_mutex_unlock(&klock);
        if (!has) {
            r->rc = RC_NO_DATA_IN_CHANNEL;
            return;
        }
        Storage *st = calloc(1, sizeof *st);
        if (!st) rt_fatal("switch1: out of memory");
        *st = a->out;
        out_object(r, sobj_new("am:IStorage", storage_handle, st));
        return;
    }
    case 103: { // PushInteractiveInData(IStorage): the title's verdict on the text
        SObj *o = in_object(r, 0);
        Storage *st = o->state;
        uint32_t verdict;
        if (!a->checking || st->size < 4) rt_fatal("switch1: unexpected data pushed to the software keyboard");
        memcpy(&verdict, st->data, 4);
        if (verdict == 0) { // success
            swkbd_reply(a);
            lib_applet_complete(a);
        } else if (verdict != 3) { // anything but silent: the title rejected the text
            rt_fatal("switch1: the title rejected the software keyboard's text (%u)", verdict);
        }
        return;
    }
    case 104: { // PopInteractiveOutData -> IStorage
        pthread_mutex_lock(&klock);
        int has = a->has_inter_out;
        a->has_inter_out = 0;
        event_clear(a->inter_event);
        pthread_mutex_unlock(&klock);
        if (!has) {
            r->rc = RC_NO_DATA_IN_CHANNEL;
            return;
        }
        Storage *st = calloc(1, sizeof *st);
        if (!st) rt_fatal("switch1: out of memory");
        *st = a->inter_out;
        out_object(r, sobj_new("am:IStorage", storage_handle, st));
        return;
    }
    case 105: // GetPopOutDataEvent
        out_copy_handle(r, handle_open(a->out_event));
        return;
    case 106: // GetPopInteractiveOutDataEvent
        out_copy_handle(r, handle_open(a->inter_event));
        return;
    case 120: { // GetLibraryAppletInfo
        uint32_t *v = out_reserve(r, 8);
        v[0] = a->id;
        v[1] = a->mode;
        return;
    }
    }
    unknown_cmd(self, r);
}

static void library_applet_creator(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // CreateLibraryApplet(id, mode)
    case 3: { // CreateLibraryAppletEx(id, mode, thread id)
        LibApplet *a = calloc(1, sizeof *a);
        if (!a) rt_fatal("switch1: out of memory");
        a->id = in_u32(r, 0);
        a->mode = in_u32(r, 4);
        if (a->id != APPLET_SOFTWARE_KEYBOARD) rt_fatal("switch1: library applet %#x is not implemented", a->id);
        a->state_event = event_new("library applet state");
        a->out_event = event_new("library applet output");
        a->inter_event = event_new("library applet interactive output");
        out_object(r, sobj_new("am:ILibraryAppletAccessor", library_applet_handle, a));
        return;
    }
    case 10: { // CreateStorage(size)
        uint64_t size = in_u64(r, 0);
        Storage *st = calloc(1, sizeof *st);
        if (!st || !(st->data = calloc(1, size ? size : 1))) rt_fatal("switch1: out of memory");
        st->size = size;
        out_object(r, sobj_new("am:IStorage", storage_handle, st));
        return;
    }
    case 11: { // CreateTransferMemoryStorage(writable, size, transfer memory): reads and writes its memory
        uint64_t size = in_u64(r, 8);
        pthread_mutex_lock(&klock);
        KObj *k = r->ncopy ? handle_get(r->copy_h[0]) : NULL;
        uint64_t addr = k && k->type == K_TRANSFER_MEMORY ? k->addr : 0, have = k ? k->size : 0;
        pthread_mutex_unlock(&klock);
        if (!addr || size > have) rt_fatal("switch1: CreateTransferMemoryStorage without its transfer memory");
        Storage *st = calloc(1, sizeof *st);
        if (!st) rt_fatal("switch1: out of memory");
        *st = (Storage){(uint8_t *)addr, size};
        out_object(r, sobj_new("am:IStorage", storage_handle, st));
        return;
    }
    }
    unknown_cmd(self, r);
}

// ---- the proxy's interfaces ----------------------------------------------------------------

static void common_state_getter(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // GetEventHandle
        pthread_mutex_lock(&klock);
        update_msg_event();
        pthread_mutex_unlock(&klock);
        out_copy_handle(r, handle_open(am.msg_event));
        return;
    }
    case 1: // ReceiveMessage
        pthread_mutex_lock(&klock);
        if (am.focus_pending) {
            am.focus_pending = 0;
            out_u32(r, MSG_FOCUS_STATE_CHANGED);
        } else {
            r->rc = RC_NO_MESSAGES;
        }
        update_msg_event();
        pthread_mutex_unlock(&klock);
        return;
    case 5: // GetOperationMode
        *(uint8_t *)out_reserve(r, 1) = OPERATION_MODE;
        return;
    case 6: // GetPerformanceMode
        out_u32(r, OPERATION_MODE);
        return;
    case 8: // GetBootMode: normal
        out_reserve(r, 1);
        return;
    case 9: // GetCurrentFocusState: in focus
        *(uint8_t *)out_reserve(r, 1) = 1;
        return;
    case 60: // GetDefaultDisplayResolution
        out_u32(r, DISPLAY_WIDTH);
        out_u32(r, DISPLAY_HEIGHT);
        return;
    case 61: // GetDefaultDisplayResolutionChangeEvent
        out_copy_handle(r, new_event_handle(0));
        return;
    case 66: // SetCpuBoostMode: clocks are the host's
        return;
    case 50: // IsVrModeEnabled
    case 55: // IsInControllerFirmwareUpdateSection
        *(uint8_t *)out_reserve(r, 1) = 0;
        return;
    case 51: // SetVrModeEnabled
    case 52: // SetLcdBacklighOffEnabled
    case 53: // BeginVrModeEx
    case 54: // EndVrModeEx: there is no VR mode
        return;
    case 900: // SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled
        return;
    }
    unknown_cmd(self, r);
}

static void self_controller(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // Exit
        _exit(0);
    case 1:  // LockExit
    case 2:  // UnlockExit
    case 10: // SetScreenShotPermission
    case 11: // SetOperationModeChangedNotification: the mode never changes
    case 12: // SetPerformanceModeChangedNotification
    case 13: // SetFocusHandlingMode: never out of focus
    case 14: // SetRestartMessageEnabled
    case 16: // SetOutOfFocusSuspendingEnabled
    case 19: // SetAlbumImageOrientation
    case 50: // SetHandlesRequestToDisplay
    case 62: // SetIdleTimeDetectionExtension
    case 65: // ReportUserIsActive
    case 68: // SetAutoSleepDisabled
        return;
    case 9: // GetLibraryAppletLaunchableEvent
        out_copy_handle(r, new_event_handle(1));
        return;
    case 40: // CreateManagedDisplayLayer -> layer
        out_u64(r, vi_layer_new());
        return;
    case 44: { // CreateManagedDisplaySeparableLayer -> display layer, recording layer
        uint64_t *l = out_reserve(r, 16);
        l[0] = vi_layer_new();
        l[1] = vi_layer_new();
        return;
    }
    case 69: // IsAutoSleepDisabled
        out_reserve(r, 1);
        return;
    case 90: // GetAccumulatedSuspendedTickValue: never suspended
        out_u64(r, 0);
        return;
    case 91: // GetAccumulatedSuspendedTickChangedEvent
        out_copy_handle(r, new_event_handle(0));
        return;
    }
    unknown_cmd(self, r);
}

static void window_controller(SObj *self, Req *r) {
    switch (r->cmd) {
    case 1: // GetAppletResourceUserId
        out_u64(r, APPLET_RESOURCE_USER_ID);
        return;
    case 10: // AcquireForegroundRights
        return;
    }
    unknown_cmd(self, r);
}

static void audio_controller(SObj *self, Req *r) {
    float one = 1.0f;
    switch (r->cmd) {
    case 0: // SetExpectedMasterVolume
        return;
    case 1: // GetMainAppletExpectedMasterVolume
    case 2: // GetLibraryAppletExpectedMasterVolume
        memcpy(out_reserve(r, 4), &one, 4);
        return;
    }
    unknown_cmd(self, r);
}

static void display_controller(SObj *self, Req *r) { unknown_cmd(self, r); }
static void debug_functions(SObj *self, Req *r) { unknown_cmd(self, r); }

static void application_functions(SObj *self, Req *r) {
    switch (r->cmd) {
    case 1: { // PopLaunchParameter(kind)
        uint32_t kind = in_u32(r, 0);
        if (kind != 2 || am.launch_param_popped) { // only the preselected user, once
            r->rc = RC_NO_DATA_IN_CHANNEL;
            return;
        }
        am.launch_param_popped = 1;
        static uint8_t preselect[0x88];
        uint32_t head[2] = {0xc79497ca, 1}; // magic, an account is selected
        memcpy(preselect, head, 8);
        memcpy(preselect + 8, switch1_user_id, 16);
        static Storage st = {preselect, sizeof preselect};
        out_object(r, sobj_new("am:IStorage", storage_handle, &st));
        return;
    }
    case 20: // EnsureSaveData(user) -> required size: none
        out_u64(r, 0);
        return;
    case 21: { // GetDesiredLanguage
        uint64_t lang = 0;
        memcpy(&lang, "en-US", 5);
        out_u64(r, lang);
        return;
    }
    case 27: // CreateCacheStorage(index, sizes) -> (target media: nand, required size: none)
        out_u32(r, 1);
        out_u64(r, 0);
        return;
    case 28: // GetSaveDataSizeMax -> (normal, journal)
        out_u64(r, 0xfffffffull);
        out_u64(r, 0xfffffffull);
        return;
    case 29: // GetCacheStorageMax -> (max index, max journal size)
        out_u32(r, 0);
        out_u64(r, 0);
        return;
    case 30: // BeginBlockingHomeButtonShortAndLongPressed
    case 31:
    case 32:
    case 33:
        return;
    case 22: // SetTerminateResult(result): reported, since a Break follows
        fprintf(stderr, "theseus: switch1: the title set its terminate result to %#x\n", in_u32(r, 0));
        return;
    case 66: // InitializeGamePlayRecording
    case 67: // SetGamePlayRecordingState
    case 90: // EnableApplicationCrashReport
        return;
    case 40: // NotifyRunning -> whether the title may run now
        *(uint8_t *)out_reserve(r, 1) = 1;
        return;
    case 50: { // GetPseudoDeviceId
        uint64_t *id = out_reserve(r, 16);
        id[0] = 0x5468657365757331ull, id[1] = 1;
        return;
    }
    case 123: // GetPreviousProgramIndex: none
        out_u32(r, (uint32_t)-1);
        return;
    case 130: // GetGpuErrorDetectedSystemEvent
    case 210: // (20.0.0+) an event that is never signaled
        out_copy_handle(r, new_event_handle(0));
        return;
    case 220: // SetAudioOutputPolicy(u8)
        return;
    }
    unknown_cmd(self, r);
}

static void application_proxy(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: out_object(r, sobj_new("am:ICommonStateGetter", common_state_getter, NULL)); return;
    case 1: out_object(r, sobj_new("am:ISelfController", self_controller, NULL)); return;
    case 2: out_object(r, sobj_new("am:IWindowController", window_controller, NULL)); return;
    case 3: out_object(r, sobj_new("am:IAudioController", audio_controller, NULL)); return;
    case 4: out_object(r, sobj_new("am:IDisplayController", display_controller, NULL)); return;
    case 11: out_object(r, sobj_new("am:ILibraryAppletCreator", library_applet_creator, NULL)); return;
    case 20: out_object(r, sobj_new("am:IApplicationFunctions", application_functions, NULL)); return;
    case 1000: out_object(r, sobj_new("am:IDebugFunctions", debug_functions, NULL)); return;
    }
    unknown_cmd(self, r);
}

static void proxy_service(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // OpenApplicationProxy(pid, process handle)
        out_object(r, sobj_new("am:IApplicationProxy", application_proxy, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_appletoe_open(void) {
    pthread_mutex_lock(&klock);
    if (!am.msg_event) {
        am.msg_event = event_new("am messages");
        am.focus_pending = 1; // the first message an application gets
        update_msg_event();
    }
    pthread_mutex_unlock(&klock);
    return sobj_new("appletOE", proxy_service, NULL);
}
