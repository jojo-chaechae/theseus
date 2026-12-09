// "bsd:u" (also :s, :a): BSD sockets. The console is offline: the client registers, and every
// socket call fails with "network is down".
#include "horizon.h"

#define BSD_ENETDOWN 50

static void bsd_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // RegisterClient(config, pid, transfer memory size, transfer memory): errno 0
        out_u32(r, 0);
        return;
    case 1: // StartMonitoring(pid)
        return;
    case 26: // Close(fd)
        out_u32(r, 0);
        out_u32(r, 0);
        return;
    default: // Socket, Connect, Poll, Select, ...: (ret, errno)
        if (r->cmd > 40) unknown_cmd(self, r);
        out_u32(r, (uint32_t)-1);
        out_u32(r, BSD_ENETDOWN);
        return;
    }
}

SObj *srv_bsd_open(void) { return sobj_new("bsd", bsd_handle, NULL); }
