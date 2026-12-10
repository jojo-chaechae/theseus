// "ectx:aw" (the error context registrar) and "prepo:u" (play reports): a title hands these what it would
// show on a crash or report as statistics; nothing here reads them, so every command succeeds and returns nothing.
#include "horizon.h"

static void ectx_handle(SObj *self, Req *r) {
    (void)self;
    (void)r;
}

SObj *srv_ectx_open(void) { return sobj_new("ectx:aw", ectx_handle, NULL); }
SObj *srv_prepo_open(void) { return sobj_new("prepo:u", ectx_handle, NULL); }
