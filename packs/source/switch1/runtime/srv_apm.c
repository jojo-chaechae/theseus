// "apm": performance modes. The title always runs docked-or-handheld agnostic at the default
// configuration; configuration changes are recorded and read back, nothing else.
#include "horizon.h"

static uint32_t configs[2] = {0x00010000, 0x00020003}; // handheld, docked defaults

static void session_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // SetPerformanceConfiguration(mode, config)
        configs[in_u32(r, 0) & 1] = in_u32(r, 4);
        return;
    case 1: // GetPerformanceConfiguration(mode)
        out_u32(r, configs[in_u32(r, 0) & 1]);
        return;
    }
    unknown_cmd(self, r);
}

static void apm_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // OpenSession
        out_object(r, sobj_new("apm:ISession", session_handle, NULL));
        return;
    case 1: // GetPerformanceMode
        out_u32(r, OPERATION_MODE);
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_apm_open(void) { return sobj_new("apm", apm_handle, NULL); }
