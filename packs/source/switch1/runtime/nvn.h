// NVN adapters save arguments from the guest registers, call original(c) and leave results
// in those same registers. Only dispatch through nvn_trace.c, never look up a wrapped PC again.
#pragma once
#include "theseus/rt.h"

typedef void (*NvnAdapter)(ThCtx *, ThGuestFn);
NvnAdapter nvn_ops_adapter(const char *name);
void nvn_ops_start(int trace_ops);
