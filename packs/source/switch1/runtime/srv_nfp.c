// "nfp:user": amiibo. No reader is attached, so no device is ever listed and no tag ever shows up.
#include "horizon.h"

enum { RC_NFP_DEVICE_NOT_FOUND = 0x8073 }; // module 115, description 64

static uint32_t never_event(void) {
    KObj *e = event_new("nfp event");
    uint32_t h = handle_open(e);
    pthread_mutex_lock(&klock);
    obj_release(e); // the handle holds it
    pthread_mutex_unlock(&klock);
    return h;
}

static void nfp_user(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0:   // Initialize(aruid, pid, mcu version)
    case 1:   // Finalize
    case 3:   // StartDetection(device)
    case 4:   // StopDetection(device)
    case 25:  // StartDetectionWithFilter
    case 300: // InitializeEx
        return;
    case 2: // ListDevices -> count
        out_u32(r, 0);
        return;
    case 17: // AttachActivateEvent(device)
    case 18: // AttachDeactivateEvent(device)
        out_copy_handle(r, never_event());
        return;
    case 19: // GetState: initialized
        out_u32(r, 1);
        return;
    case 23: // AttachAvailabilityChangeEvent
        out_copy_handle(r, never_event());
        return;
    case 5 ... 16:
    case 20 ... 22:
    case 24:
        r->rc = RC_NFP_DEVICE_NOT_FOUND;
        return;
    }
    unknown_cmd(self, r);
}

static void nfp_manager(SObj *self, Req *r) {
    if (r->cmd == 0) { // CreateUserInterface
        out_object(r, sobj_new("nfp:IUser", nfp_user, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_nfp_open(void) { return sobj_new("nfp:user", nfp_manager, NULL); }
