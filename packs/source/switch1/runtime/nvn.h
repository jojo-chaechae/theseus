// NVN adapters save arguments from the guest registers, call original(c) and leave results
// in those same registers. Only dispatch through nvn_trace.c, never look up a wrapped PC again.
#pragma once
#include "theseus/rt.h"

typedef void (*NvnAdapter)(ThCtx *, ThGuestFn);
NvnAdapter nvn_ops_adapter(const char *name);

NvnAdapter nvn_resource_adapter(const char *name);
void nvn_forget_handles(uint64_t device);
uint64_t nvn_descriptor(uint64_t base, uint32_t index, int sampler, const uint32_t *words);
void nvn_registration_counts(uint64_t *known, uint64_t *unknown);

typedef struct {
    uint64_t address, generation, storage_generation;
    unsigned char builder[128], view[40];
} NvnImage;
void nvn_image(NvnImage *out, uint64_t address, uint64_t view);

typedef struct NvnLog NvnLog;
NvnAdapter nvn_command_adapter(const char *name);
void nvn_retain_logs(NvnLog **out, const uint64_t *handles, size_t count, const char *name, uint64_t pc);
void nvn_release_log(NvnLog *log);

typedef struct {
    uint64_t queue, queue_generation, serial;
    enum { SUBMIT, FENCE, WAIT, FLUSH, FINISH, PRESENT, ACTIONS } action;
    uint64_t target, generation; // sync or window
    uint32_t condition, flags;
    int32_t slot;
    uint8_t result; // QueueWaitSync
    int32_t count;
    uint64_t *handles;
    NvnLog **logs;
} NvnOp;

// A consumer borrows the operation and its immutable command logs for the duration of the call.
typedef void (*NvnConsume)(const NvnOp *);
void nvn_ops_start(int trace_ops, int record_commands, NvnConsume consumer);
