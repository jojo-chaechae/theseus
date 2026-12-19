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
// Entry `index` (8 words) of a texture or sampler pool object, NULL when out of its range or
// its storage is unknown; the guest may rewrite it later.
const uint32_t *nvn_pool_entry(uint64_t pool, int sampler, uint32_t index);
int nvn_pool_info(uint64_t pool, int sampler, const uint8_t **base, uint32_t *count); // pool base + entry count
uint64_t nvn_resources_generation(void); // bumped on every resource registration
// The storage (memory pool object, offset) of the texture registered at a texture pool index,
// while the pool entry still holds what was registered there: 1, else 0.
int nvn_pool_texture(uint64_t pool, uint32_t index, uint64_t *memory, uint64_t *offset);
// The storage address a memory pool object was built with, 0 if unknown.
uint64_t nvn_memory_storage(uint64_t pool);

typedef struct {
    uint64_t address, generation, storage_generation;
    unsigned char builder[128], view[40];
} NvnImage;
void nvn_image(NvnImage *out, uint64_t address, uint64_t view);

typedef struct NvnLog NvnLog;
NvnAdapter nvn_command_adapter(const char *name);
void nvn_retain_logs(NvnLog **out, const uint64_t *handles, size_t count, const char *name, uint64_t pc);
void nvn_release_log(NvnLog *log);
void nvn_commands_start(int replace);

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
void nvn_null_consume(const NvnOp *op);
// The texture a window presents from slot, 0 if none.
uint64_t nvn_window_texture(uint64_t window, int32_t slot);
// The crop rectangle a window presents (x, y, width, height), all zero when unset.
void nvn_window_crop(uint64_t window, int32_t out[4]);
// The window texture slot a texture is, -1 if it is no window's.
int32_t nvn_window_slot(uint64_t texture);
// NVN device modes: depth range 0..1 (else -1..1), window origin upper left (else lower left).
void nvn_device_modes(int *zero_to_one, int *upper_left);
// The GNM backend (nvn_gnm.c), on hosts built with opengnm.
void nvn_gnm_consume(const NvnOp *op);
// Block until the GPU work a fenced sync waits for has finished (GNM backend only; the
// null backend registers no waiter and its syncs are already "signaled").
void nvn_gnm_fence_wait(uint64_t sync, uint64_t generation);
int nvn_gnm_fence_signaled(uint64_t sync, uint64_t generation);
// The backend completion waiter SyncWait blocks on, or NULL for none.
void nvn_ops_fence_waiter(void (*fn)(uint64_t, uint64_t));
void nvn_ops_fence_signaler(int (*fn)(uint64_t, uint64_t));
void nvn_ops_start(int trace_ops, int record_commands, int replace, NvnConsume consumer);
void nvn_ops_prof(uint64_t *drain_ns, uint64_t *outside_ns); // debug: drain() total and guest time outside enqueue, snapshot+reset
