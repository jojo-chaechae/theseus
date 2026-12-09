// "nifm:u" (also :a, :s): network interface management. The console is offline: no request is
// ever accepted, no address is held, and a submitted request fails.
#include "horizon.h"

#include <stdlib.h>

#define RESULT_NO_NETWORK 0x2586e // module 110, description 300

typedef struct {
    KObj *event[2];
    int submitted;
} Request;

static void request_handle(SObj *self, Req *r) {
    Request *q = self->state;
    switch (r->cmd) {
    case 0: // GetRequestState: free (1)
        out_u32(r, 1);
        return;
    case 1: // GetResult
        r->rc = q->submitted ? RESULT_NO_NETWORK : 0;
        return;
    case 2: // GetSystemEventReadableHandles
        out_copy_handle(r, handle_open(q->event[0]));
        out_copy_handle(r, handle_open(q->event[1]));
        return;
    case 3: // Cancel
        q->submitted = 0;
        return;
    case 4: // Submit
        q->submitted = 1;
        event_signal(q->event[0]);
        event_signal(q->event[1]);
        return;
    case 5:  // SetRequirement
    case 6:  // SetRequirementPreset
    case 8:  // SetPriority
    case 9:  // SetNetworkProfileId
    case 10: // SetRejectable
    case 11: // SetConnectionConfirmationOption
    case 12: // SetPersistent
    case 13: // SetInstant
    case 14: // SetSustainable
    case 15: // SetRawPriority
    case 16: // SetGreedy
    case 17: // SetSharable
    case 18: // SetRequirementByRevision
        return;
    }
    unknown_cmd(self, r);
}

static void service_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 1: // GetClientId
        out_u64(r, 1);
        return;
    case 4: { // CreateRequest(requirement)
        Request *q = calloc(1, sizeof *q);
        q->event[0] = event_new("nifm request");
        q->event[1] = event_new("nifm request (error)");
        out_object(r, sobj_new("nifm:IRequest", request_handle, q));
        return;
    }
    case 12: // GetCurrentIpAddress: none
        r->rc = RESULT_NO_NETWORK;
        return;
    case 18: // GetInternetConnectionStatus
        out_reserve(r, 3);
        return;
    case 21: // IsAnyInternetRequestAccepted
    case 22: // IsAnyForegroundRequestAccepted
        out_reserve(r, 1);
        return;
    }
    unknown_cmd(self, r);
}

static void factory_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 4: // CreateGeneralServiceOld(pid)
    case 5: // CreateGeneralService(pid)
        out_object(r, sobj_new("nifm:IGeneralService", service_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_nifm_open(void) { return sobj_new("nifm", factory_handle, NULL); }
