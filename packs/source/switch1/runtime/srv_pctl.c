// "pctl": parental controls. No restrictions are set.
#include "horizon.h"

static void service_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 1:    // Initialize
    case 1001: // CheckFreeCommunicationPermission
    case 1013: // ConfirmStereoVisionPermission
        return;
    case 1006: // IsRestrictionTemporaryUnlocked
    case 1031: // IsRestrictionEnabled
        out_reserve(r, 1);
        return;
    }
    unknown_cmd(self, r);
}

static void factory_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // CreateService(pid)
    case 1: // CreateServiceWithoutInitialize(pid)
        out_object(r, sobj_new("pctl:IParentalControlService", service_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_pctl_open(void) { return sobj_new("pctl", factory_handle, NULL); }
