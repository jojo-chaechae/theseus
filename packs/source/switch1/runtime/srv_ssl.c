// "ssl": TLS. The console is offline, so a title can set a context up but never open a
// connection.
#include "horizon.h"

#define RESULT_NO_NETWORK 0x2586e // as nifm: module 110, description 300

static void context_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0:  // SetOption
    case 4:  // ImportServerPki: the id is 0
    case 5:  // ImportClientPki
    case 6:  // RemovePki
    case 7:  // RegisterInternalPki
    case 8:  // AddPolicyOid
    case 9:  // ImportCrl
    case 10: // RemoveCrl
        if (r->cmd == 4 || r->cmd == 5 || r->cmd == 7 || r->cmd == 9) out_u64(r, 0);
        return;
    case 1: // GetOption
        out_u32(r, 0);
        return;
    case 2: // CreateConnection
        r->rc = RESULT_NO_NETWORK;
        return;
    case 3: // GetConnectionCount
        out_u32(r, 0);
        return;
    }
    unknown_cmd(self, r);
}

static void ssl_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // CreateContext(version, pid)
        out_object(r, sobj_new("ssl:ISslContext", context_handle, NULL));
        return;
    case 1: // GetContextCount
        out_u32(r, 0);
        return;
    case 5: // SetInterfaceVersion
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_ssl_open(void) { return sobj_new("ssl", ssl_handle, NULL); }
