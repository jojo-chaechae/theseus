// "lm": the log manager. Log packets go to stderr as "[lm] <text>".
#include "horizon.h"

#include <stdio.h>

// A packet: a 0x18-byte header (process id, thread id, flags, severity, verbosity, payload size),
// then chunks of (id, ULEB128 size, data); chunk 2 is the text.
static void print_packet(const uint8_t *p, uint64_t size) {
    if (size < 0x18) return;
    const uint8_t *q = p + 0x18, *end = p + size;
    while (q < end) {
        uint8_t id = *q++;
        uint64_t n = 0;
        for (int shift = 0; q < end; shift += 7) {
            uint8_t b = *q++;
            n |= (uint64_t)(b & 0x7f) << shift;
            if (!(b & 0x80)) break;
        }
        if (n > (uint64_t)(end - q)) return;
        if (id == 2) fprintf(stderr, "[lm] %.*s%s", (int)n, (const char *)q, n && q[n - 1] == '\n' ? "" : "\n");
        q += n;
    }
}

static void logger_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // Log
        Buf b = buf_in(r, 0);
        print_packet((const uint8_t *)b.addr, b.size);
        return;
    }
    case 1: // SetDestination
        return;
    }
    unknown_cmd(self, r);
}

static void lm_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // OpenLogger
        out_object(r, sobj_new("lm:ILogger", logger_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_lm_open(void) { return sobj_new("lm", lm_handle, NULL); }
