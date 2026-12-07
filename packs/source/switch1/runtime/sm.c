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
