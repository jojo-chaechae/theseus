// NVN adapters save arguments from the guest registers, call original(c) and leave results
// in those same registers. Only dispatch through nvn_trace.c, never look up a wrapped PC again.
#pragma once
#include "theseus/rt.h"

typedef void (*NvnAdapter)(ThCtx *, ThGuestFn);
NvnAdapter nvn_ops_adapter(const char *name);
void nvn_ops_start(int trace_ops);

NvnAdapter nvn_resource_adapter(const char *name);
void nvn_forget_handles(uint64_t device);
uint64_t nvn_descriptor(uint64_t base, uint32_t index, int sampler, const uint32_t *words);
void nvn_registration_counts(uint64_t *known, uint64_t *unknown);
