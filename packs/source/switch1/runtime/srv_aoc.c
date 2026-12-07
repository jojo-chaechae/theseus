// "aoc:u": add-on content. No add-on content is installed.
#include "horizon.h"

static void aoc_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 2: // CountAddOnContent(pid)
        out_u32(r, 0);
        return;
    case 3: // ListAddOnContent(offset, count, pid) -> count written
        out_u32(r, 0);
        return;
    case 5: // GetAddOnContentBaseId(pid)
        out_u64(r, (cfg.program_id & ~0xfffull) + 0x1000);
        return;
    case 7: // PrepareAddOnContent(index, pid): nothing to prepare
        rt_fatal("switch1: aoc:u: PrepareAddOnContent with no add-on content installed");
    }
    unknown_cmd(self, r);
}

SObj *srv_aoc_open(void) { return sobj_new("aoc:u", aoc_handle, NULL); }
