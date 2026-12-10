// The service manager ("sm:"): hands out sessions to the services this pack implements.
#include "horizon.h"

#include <string.h>

typedef struct {
    const char *name;
    SObj *(*open)(void);
} Service;

// Every service a title can get; a name not listed stops the program.
static const Service services[] = {
    {"lm", srv_lm_open},
    {"apm", srv_apm_open},
    {"appletOE", srv_appletoe_open},
    {"aoc:u", srv_aoc_open},
    {"pctl", srv_pctl_open},
    {"pctl:s", srv_pctl_open},
    {"pctl:r", srv_pctl_open},
    {"pctl:a", srv_pctl_open},
    {"nvdrv", srv_nvdrv_open},
    {"nvdrv:a", srv_nvdrv_open},
    {"nvdrv:s", srv_nvdrv_open},
    {"nvdrv:t", srv_nvdrv_open},
    {"time:u", srv_time_open},
    {"time:a", srv_time_open},
    {"time:s", srv_time_open},
    {"fsp-srv", srv_fs_open},
    {"acc:u0", srv_acc_open},
    {"set", srv_set_open},
    {"hid", srv_hid_open},
    {"vi:u", srv_vi_open},
    {"vi:s", srv_vi_open},
    {"vi:m", srv_vi_open},
    {"pl:u", srv_pl_open},
    {"audren:u", srv_audren_open},
    {"audout:u", srv_audout_open},
    {"mm:u", srv_mm_open},
    {"ssl", srv_ssl_open},
    {"bsd:u", srv_bsd_open},
    {"bsd:s", srv_bsd_open},
    {"bsd:a", srv_bsd_open},
    {"nifm:u", srv_nifm_open},
    {"nifm:a", srv_nifm_open},
    {"nifm:s", srv_nifm_open},
    {"ectx:aw", srv_ectx_open},
    {"prepo:u", srv_prepo_open},
    {"nfp:user", srv_nfp_open},
    {"hwopus", srv_hwopus_open},
    {NULL, NULL},
};

static void sm_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // RegisterClient
        return;
    case 1: { // GetServiceHandle
        char name[9] = {0};
        memcpy(name, r->in, r->in_size < 8 ? r->in_size : 8);
        for (const Service *s = services; s->name; s++)
            if (strcmp(s->name, name) == 0) {
                out_move_handle(r, session_new(s->open()));
                return;
            }
        rt_fatal("switch1: service \"%s\" is not implemented", name);
    }
    }
    unknown_cmd(self, r);
}

SObj *sm_open(void) { return sobj_new("sm:", sm_handle, NULL); }
