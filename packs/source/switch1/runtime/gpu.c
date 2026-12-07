// The GPU's command processor. A submission is a list of GPFIFO entries, each naming a command
// list (pushbuffer) in GPU memory. A command list is a stream of method calls: a header word
//   bits 0-12 method, 13-15 subchannel, 16-28 count (or immediate data), 29-31 mode
// followed by the values. Methods below 0x40 go to the channel itself (binding classes to
// subchannels, semaphores, syncpoints); the rest go to the engine bound to the subchannel.
//
// What runs: semaphore releases and reports (the CPU polls them), inline-to-memory uploads and
// pitch-linear copies. Drawing, compute and every other engine method only set registers; the
// work they start is not done (docs/dev/debt.md).
#define _GNU_SOURCE // clock_gettime
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    CLASS_2D = 0x902d,
    CLASS_INLINE = 0xa140, // inline-to-memory
    CLASS_DMA = 0xb0b5,    // copy engine
    CLASS_3D = 0xb197,
    CLASS_COMPUTE = 0xb1c0,
};

// The register file of each subchannel's engine, by method number.
#define NREGS 0x1000
static struct {
    uint32_t cls[8];
    uint32_t regs[8][NREGS];
    uint32_t host[0x40];
    // An inline-to-memory upload in progress: where the next word goes, words left.
    uint8_t *upload;
    uint32_t upload_left;
    int upload_sub;
} g;

static int trace = -1;

// GPU timestamps count at 19.2 MHz.
static uint64_t gpu_ticks(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    uint64_t ns = (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
    return ns / 625 * 12; // 19.2 MHz = 12 / 625 ns
}

static uint64_t va_of(uint32_t hi, uint32_t lo) { return (uint64_t)(hi & 0xff) << 32 | lo; }

static void write_u32(uint64_t va, uint32_t v) {
    __atomic_store_n((uint32_t *)gpu_translate(va, 4), v, __ATOMIC_RELEASE);
}

// A four-word semaphore or report: the value, then the timestamp; the value goes last.
static void write_long(uint64_t va, uint64_t v) {
    uint64_t *p = gpu_translate(va, 16);
    __atomic_store_n(&p[1], gpu_ticks(), __ATOMIC_RELAXED);
    __atomic_store_n(&p[0], v, __ATOMIC_RELEASE);
}

// The GPU waits for memory the CPU has not written yet: nothing would ever write it, since the
// work runs inside the submission.
_Noreturn static void stuck_acquire(const char *what, uint64_t va, uint32_t want, uint32_t have) {
    rt_fatal("switch1: gpu: %s on %#llx waits for %#x, memory holds %#x", what, (unsigned long long)va, want, have);
}

static void host_method(int sub, uint32_t m, uint32_t v) {
    g.host[m] = v;
    switch (m) {
    case 0x00: // BindObject: the class on this subchannel
        g.cls[sub] = v & 0xffff;
        return;
    case 0x07: { // SemaphoreOperation: on SemaphoreAddressHigh/Low (4/5), payload (6)
        uint64_t va = va_of(g.host[4], g.host[5]);
        uint32_t payload = g.host[6], op = v & 0x1f;
        if (op == 2) { // release
            if (v >> 24 & 1) write_u32(va, payload);
            else write_long(va, payload);
            return;
        }
        uint32_t have = __atomic_load_n((uint32_t *)gpu_translate(va, 4), __ATOMIC_ACQUIRE);
        if (op == 1 && have == payload) return;                     // acquire equal
        if (op == 4 && (int32_t)(have - payload) >= 0) return;    // acquire greater or equal
        if (op == 8 && (have & payload)) return;                    // acquire and
        if (op == 1 || op == 4 || op == 8) stuck_acquire("a channel semaphore acquire", va, payload, have);
        rt_fatal("switch1: gpu: channel semaphore operation %#x is not implemented", v);
    }
    }
    // Nop (2), interrupts, cache flushes, WaitForIdle (0x1e) and the rest change nothing here.
    // Syncpoint operations (0x1c/0x1d) are accounted for by the submission's fence flags.
}

// Inline-to-memory: LaunchDma (0x6c) starts an upload of LineLengthIn (0x60) x LineCount (0x61)
// bytes to OffsetOut (0x62/0x63), whose words come with LoadInlineData (0x6d). The 3D and compute
// engines carry the same methods.
static void inline_launch(int sub, uint32_t v) {
    uint32_t *r = g.regs[sub];
    uint32_t len = r[0x60], lines = r[0x61];
    uint64_t dst = va_of(r[0x62], r[0x63]);
    if (!(v & 1)) rt_fatal("switch1: gpu: an inline upload into a block-linear surface is not implemented");
    if (lines > 1 && r[0x64] != len)
        rt_fatal("switch1: gpu: an inline upload with pitch %#x for lines of %#x bytes is not implemented", r[0x64], len);
    uint64_t bytes = (uint64_t)len * lines;
    g.upload = bytes ? gpu_translate(dst, bytes) : NULL;
    g.upload_left = (uint32_t)bytes;
    g.upload_sub = sub;
}

static void inline_data(int sub, uint32_t v) {
    if (!g.upload_left || g.upload_sub != sub) rt_fatal("switch1: gpu: inline data without an upload");
    uint32_t n = g.upload_left < 4 ? g.upload_left : 4;
    memcpy(g.upload, &v, n);
    g.upload += n;
    g.upload_left -= n;
}

// 3D and compute ReportSemaphore (0x6c0-0x6c3): address, payload, then the operation:
//   bits 0-1 release, acquire, report counter, trap; 28 one word instead of value + timestamp.
static void report(int sub, uint32_t v) {
    uint32_t *r = g.regs[sub];
    uint64_t va = va_of(r[0x6c0], r[0x6c1]);
    uint32_t payload = r[0x6c2];
    int short_ = v >> 28 & 1;
    switch (v & 3) {
    case 0: // release
        if (short_) write_u32(va, payload);
        else write_long(va, payload);
        return;
    case 1: { // acquire
        uint32_t have = __atomic_load_n((uint32_t *)gpu_translate(va, 4), __ATOMIC_ACQUIRE);
        if (have != payload) stuck_acquire("a report semaphore acquire", va, payload, have);
        return;
    }
    case 2: { // report counter: bits 23-27 which. 0 is the payload; nothing is drawn, so every
              // count is 0.
        uint32_t which = v >> 23 & 0x1f;
        uint64_t value = which == 0 ? payload : 0;
        if (short_) write_u32(va, (uint32_t)value);
        else write_long(va, value);
        return;
    }
    }
    rt_fatal("switch1: gpu: report operation %#x is not implemented", v);
}

// Copy engine LaunchDma (0xc0): bits 3-4 semaphore (none, one word, value + timestamp), 7/8 the
// source/destination layout is pitch linear, 9 several lines. Offsets in (0x100/0x101) and out
// (0x102/0x103), pitches (0x104/0x105), LineLengthIn (0x106), LineCount (0x107); the semaphore
// (0x90/0x91, payload 0x92).
static void dma_launch(int sub, uint32_t v) {
    uint32_t *r = g.regs[sub];
    uint32_t len = r[0x106], lines = v >> 9 & 1 ? r[0x107] : 1;
    if ((v >> 7 & 1) && (v >> 8 & 1)) {
        uint64_t src = va_of(r[0x100], r[0x101]), dst = va_of(r[0x102], r[0x103]);
        for (uint32_t i = 0; i < lines; i++) {
            uint64_t so = (uint64_t)i * r[0x104], d = (uint64_t)i * r[0x105];
            if (len) memmove(gpu_translate(dst + d, len), gpu_translate(src + so, len), len);
        }
    } else if (trace) {
        fprintf(stderr, "[gpu] copy with a block-linear side dropped (%#x)\n", v);
    }
    uint32_t sem = v >> 3 & 3;
    uint64_t sva = va_of(r[0x90], r[0x91]);
    if (sem == 1) write_u32(sva, r[0x92]);
    else if (sem == 2) write_long(sva, r[0x92]);
}

static void engine_method(int sub, uint32_t m, uint32_t v) {
    uint32_t cls = g.cls[sub];
    if (m >= NREGS) rt_fatal("switch1: gpu: method %#x of class %#x", m, cls);
    g.regs[sub][m] = v;
    if (trace > 1) fprintf(stderr, "[gpu] %x.%x = %#x\n", cls, m, v);
    switch (cls) {
    case CLASS_INLINE:
    case CLASS_3D:
    case CLASS_COMPUTE:
        if (m == 0x6c) return inline_launch(sub, v);
        if (m == 0x6d) return inline_data(sub, v);
        if (cls != CLASS_INLINE && m == 0x6c3) return report(sub, v);
        return;
    case CLASS_DMA:
        if (m == 0xc0) return dma_launch(sub, v);
        return;
    case CLASS_2D:
        return;
    }
    rt_fatal("switch1: gpu: method %#x on subchannel %d, which has class %#x", m, sub, cls);
}

static void method(int sub, uint32_t m, uint32_t v) {
    if (m < 0x40) host_method(sub, m, v);
    else engine_method(sub, m, v);
}

static void run_list(const uint32_t *w, uint32_t n) {
    uint32_t i = 0;
    while (i < n) {
        uint32_t h = w[i++];
        uint32_t m = h & 0x1fff, sub = h >> 13 & 7, count = h >> 16 & 0x1fff, mode = h >> 29;
        if (count > n - i && mode != 4 && mode != 0) rt_fatal("switch1: gpu: a command list method runs past its end");
        switch (mode) {
        case 0: // tertiary operations: subdevice masks (one GPU here); nothing else is in use
            if (h >> 16 & 3) continue;
            if (h == 0) continue;
            rt_fatal("switch1: gpu: command list header %#x is not implemented", h);
        case 1: // incrementing
            for (uint32_t j = 0; j < count; j++) method((int)sub, m + j, w[i++]);
            continue;
        case 3: // non-incrementing
            for (uint32_t j = 0; j < count; j++) method((int)sub, m, w[i++]);
            continue;
        case 4: // immediate: the count is the value
            method((int)sub, m, count);
            continue;
        case 5: // increment once
            for (uint32_t j = 0; j < count; j++) method((int)sub, j ? m + 1 : m, w[i++]);
            continue;
        case 7: // end of the segment
            return;
        }
        rt_fatal("switch1: gpu: command list header %#x is not implemented", h);
    }
}

// A GPFIFO entry: bits 2-39 the list's GPU address, 42-62 its length in words. A length of 0 is
// a control entry (no list).
void gpu_submit(const uint64_t *entries, uint32_t n) {
    if (trace < 0) trace = getenv("THESEUS_TRACE_GPU") ? atoi(getenv("THESEUS_TRACE_GPU")) : 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t e = entries[i];
        uint64_t va = e & 0xfffffffffcull;
        uint32_t words = (uint32_t)(e >> 42 & 0x1fffff);
        if (trace) fprintf(stderr, "[gpu] list %#llx, %u words\n", (unsigned long long)va, words);
        if (!words) continue;
        run_list(gpu_translate(va, (uint64_t)words * 4), words);
    }
}
