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

static void library_applet_creator(SObj *self, Req *r) {
    switch (r->cmd) {
    case 10: { // CreateStorage(size)
        uint64_t size = in_u64(r, 0);
        Storage *st = calloc(1, sizeof *st);
        if (!st || !(st->data = calloc(1, size ? size : 1))) rt_fatal("switch1: out of memory");
        st->size = size;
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
    case 130: // GetGpuErrorDetectedSystemEvent
        out_copy_handle(r, new_event_handle(0));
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
