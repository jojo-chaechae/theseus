// "mm:u": multimedia clock requests. A title asks for a minimum rate for a module (the video
// decoder, say) while it uses it; rates are recorded and read back, no clock changes.
#include "horizon.h"

#include <string.h>

#define MAX_REQUESTS 32
static struct {
    int used;
    uint32_t module, rate;
} requests[MAX_REQUESTS]; // id = index + 1
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

// The request for `module` made with the old commands, which name the module instead of an id.
static int by_module(uint32_t module) {
    for (int i = 0; i < MAX_REQUESTS; i++)
        if (requests[i].used && requests[i].module == module) return i;
    return -1;
}

static int by_id(uint32_t id) { return id >= 1 && id <= MAX_REQUESTS && requests[id - 1].used ? (int)id - 1 : -1; }

static int request_new(uint32_t module) {
    for (int i = 0; i < MAX_REQUESTS; i++)
        if (!requests[i].used) {
            requests[i].used = 1;
            requests[i].module = module;
            requests[i].rate = 0;
            return i;
        }
    rt_fatal("switch1: mm: too many clock requests");
}

static void mm_handle(SObj *self, Req *r) {
    pthread_mutex_lock(&lock);
    int i;
    switch (r->cmd) {
    case 0: // InitializeOld(module, priority, event clear mode)
        if (by_module(in_u32(r, 0)) < 0) request_new(in_u32(r, 0));
        break;
    case 1: // FinalizeOld(module)
        if ((i = by_module(in_u32(r, 0))) >= 0) requests[i].used = 0;
        break;
    case 2: // SetAndWaitOld(module, min, max)
        if ((i = by_module(in_u32(r, 0))) >= 0) requests[i].rate = in_u32(r, 4);
        break;
    case 3: // GetOld(module) -> rate
        i = by_module(in_u32(r, 0));
        out_u32(r, i >= 0 ? requests[i].rate : 0);
        break;
    case 4: // Initialize(module, priority, event clear mode) -> id
        out_u32(r, (uint32_t)request_new(in_u32(r, 0)) + 1);
        break;
    case 5: // Finalize(id)
        if ((i = by_id(in_u32(r, 0))) >= 0) requests[i].used = 0;
        break;
    case 6: // SetAndWait(id, min, max)
        if ((i = by_id(in_u32(r, 0))) >= 0) requests[i].rate = in_u32(r, 4);
        break;
    case 7: // Get(id) -> rate
        i = by_id(in_u32(r, 0));
        out_u32(r, i >= 0 ? requests[i].rate : 0);
        break;
    default:
        pthread_mutex_unlock(&lock);
        unknown_cmd(self, r);
    }
    pthread_mutex_unlock(&lock);
}

SObj *srv_mm_open(void) { return sobj_new("mm:u", mm_handle, NULL); }
