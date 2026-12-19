// The null backend for THESEUS_NVN_REPLACE. It runs no GPU work, so a title runs with
// nothing drawn: the CPU cost of the title alone. Reports a title reads back get plausible values.
#include "horizon.h"
#include "nvn_draw.h"
#include "theseus/pal.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

enum { COUNTER_TIMESTAMP = 0 };

static void visit(void *state, const NvnCommand *cmd, const void *payload) {
    (void)state;
    (void)payload;
    switch (cmd->code) {
    case NVN_ReportCounter: {
        // NVNcounterData: the counter, then the GPU timestamp in 19.2 MHz ticks.
        uint32_t type = (uint32_t)cmd->x[0];
        uint64_t ticks = pal_now_ns() * 12 / 625;
        uint64_t data[2] = {type == COUNTER_TIMESTAMP ? ticks : 1u << 20, ticks};
        gpu_maps_read(1);
        memcpy(gpu_translate(cmd->x[1], sizeof data), data, sizeof data);
        gpu_maps_read(0);
        static int shown[32];
        if (type < 32 && !shown[type]++) rt_log("nvn null: ReportCounter type %u at %#" PRIx64 "\n", type, cmd->pc);
        break;
    }
    case NVN_SignalEvent: case NVN_ReportValue:
        rt_fatal("switch1: the NVN null backend cannot run %s at %#" PRIx64, nvn_command_name(cmd->code), cmd->pc);
    default: break;
    }
}

void nvn_null_consume(const NvnOp *op) {
    static int draws = -1;
    if (draws < 0) draws = getenv("THESEUS_NVN_DRAWS") != NULL;
    if (draws) nvn_draws_check(op);
    if (op->action != SUBMIT || !op->logs) return;
    for (int32_t i = 0; i < op->count; i++) nvn_walk(op->logs[i], visit, NULL);
}
