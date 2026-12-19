// Synthetic recording, submission and nested state inheritance.
#include "../runtime/horizon.h"
#include "../runtime/nvn_commands.h"
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

_Noreturn void rt_fatal(const char *fmt, ...) {
    (void)fmt;
    abort();
}

void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

static _Atomic uint32_t inline_writes = 1; // the driver flag that lets inlined helpers write
Config cfg = {.nvn_private0 = (uintptr_t)&inline_writes};
static uint64_t result = 1;
static uint64_t objects[2][20];
static void guest(ThCtx *c) {
    memset(c, 0, sizeof *c);
    c->x[0] = result;
}

static void call(const char *name, ThCtx c) {
    if (!strncmp(name, "nvnCommandBuffer", 16)) c.x[0] = (uintptr_t)objects[c.x[0] - 1];
    NvnAdapter fn = nvn_command_adapter(name);
    assert(fn);
    fn(&c, guest);
    assert(c.x[0] == result);
}

#define CMD(name, ...) call("nvnCommandBuffer" #name, (ThCtx){.x = {__VA_ARGS__}, .pc = 0x4000})
static void seal(uint64_t buffer, uint64_t handle) {
    result = handle;
    CMD(EndRecording, buffer);
    result = 1;
}

static void forget(uint64_t handle) {
    call("nvnDeviceFinalizeCommandHandle", (ThCtx){.x = {1, handle}});
}

typedef struct {
    int count, gaps, targets, clears, arrays, deferred;
    uint32_t blend;
} State;

static uint64_t tex_address; // the texture object main initializes (its bytes are hashed)

static void visit(void *state, const NvnCommand *cmd, const void *data) {
    State *s = state;
    assert(cmd->pc == 0x4000);
    switch (cmd->code) {
    case NVN_Gap: {
        const NvnGap *gap = data;
        assert(gap->before.command == 0 && gap->after.command == 16 && gap->next == NVN_BindProgram);
        s->gaps++;
        break;
    }
    case NVN_SetRenderTargets: {
        const NvnImage *images = data;
        assert(cmd->size == 2 * sizeof *images && images[0].address == tex_address && images[0].generation);
        assert(images[0].builder[0x28] == 64 && images[0].view[4] == 3);
        assert(!images[1].address);
        s->targets++;
        break;
    }
    case NVN_ClearTexture: {
        const NvnRegion *dst = data;
        assert(dst->image.address == tex_address && dst->image.view[4] == 3 && dst->region[3] == 7);
        assert(cmd->size == sizeof *dst + 16 && !memcmp(dst + 1, "rgba", 4));
        s->clears++;
        break;
    }
    case NVN_BindVertexBuffers:
        assert(cmd->size == 32 && ((const uint64_t *)data)[3] == 4096);
        s->arrays++;
        break;
    case NVN_BindTexturesDeferred:
        assert(!data && cmd->x[3] == 0x100000123);
        s->deferred++;
        break;
    case NVN_BindBlendState:
        assert(cmd->size == 8);
        memcpy(&s->blend, data, 4);
        break;
    case NVN_DrawArrays:
        assert(s->blend == (s->count == 0 ? 11 : 22));
        assert(cmd->x[0] == 4 && cmd->x[2] == 3);
        s->count++;
        break;
    case NVN_UpdateUniformBuffer:
        assert(cmd->size == 3 && !memcmp(data, "abc", 3));
        break;
    case NVN_SetDepthRange:
        assert(cmd->s[0] == 0x3f000000 && cmd->s[1] == 0x3f800000);
        break;
    case NVN_BindProgram: {
        const NvnProgram *p = data;
        assert(p->revision && p->count == 2 && p->stride == 24 && p->stages[47] == 42);
        break;
    }
    default: abort();
    }
}

static void *read_log(void *arg) {
    State state = {0};
    nvn_walk(arg, visit, &state);
    assert(state.count == 3 && state.blend == 22 && state.gaps == 2);
    assert(state.targets == 1 && state.clears == 1 && state.arrays == 1 && state.deferred == 1);
    return NULL;
}

static void consume(const NvnOp *op) {
    assert(op->serial == 1 && op->queue == 7 && op->count == 1 && op->handles[0] == 20);
    pthread_t t;
    assert(!pthread_create(&t, NULL, read_log, op->logs[0]));
    read_log(op->logs[0]);
    assert(!pthread_join(t, NULL));
}

static void recycle(ThCtx *c) {
    // The submitted handle has already been retained before entering the guest.
    forget(20);
    CMD(BeginRecording, 2);
    CMD(Barrier, 2, 1);
    seal(2, 20);
    guest(c);
}

int main(void) {
    nvn_ops_start(1, 1, 0, consume); // trace on: the drain logs gaps in recordings
    unsigned char shaders[48] = {[47] = 42};
    call("nvnProgramSetShadersExt", (ThCtx){.x = {5, 2, (uintptr_t)shaders}});
    shaders[47] = 0;
    CMD(Initialize, 1, 3);
    assert(!inline_writes);
    objects[0][0] = 16; // a guest write outside the observed calls
    CMD(BindProgram, 1, 5, 17);
    call("nvnProgramFinalize", (ThCtx){.x = {5}});
    CMD(DrawArrays, 1, 4, 0, 3);
    uint64_t blend = 22;
    CMD(BindBlendState, 1, (uintptr_t)&blend);
    seal(1, 10);
    CMD(Finalize, 1);
    CMD(BeginRecording, 2);
    blend = 11;
    CMD(BindBlendState, 2, (uintptr_t)&blend);
    blend = 0;
    uint64_t handle = 10;
    CMD(CallCommands, 2, 1, (uintptr_t)&handle);
    CMD(DrawArrays, 2, 4, 0, 3);
    CMD(CopyCommands, 2, 1, (uintptr_t)&handle);
    forget(handle);
    char update[] = "abc";
    CMD(UpdateUniformBuffer, 2, 16, 64, 0, 3, (uintptr_t)update);
    memset(update, 0, 3);
    call("nvnCommandBufferSetDepthRange", (ThCtx){.x = {2}, .pc = 0x4000, .vreg = {{0x3f000000}, {0x3f800000}}});
    uint64_t ranges[4] = {4, 64, 8, 4096};
    CMD(BindVertexBuffers, 2, 0, 2, (uintptr_t)ranges);
    ranges[3] = 0;
    CMD(BindTexturesDeferred, 2, 1, 2, 1, 0x100000123);
    unsigned char texture[128] = {[0x28] = 64}, view[40] = {[4] = 3};
    tex_address = (uintptr_t)texture;
    uint64_t color = tex_address, ptr = (uintptr_t)view;
    nvn_resource_adapter("nvnTextureInitialize")(&(ThCtx){.x = {(uintptr_t)texture, (uintptr_t)texture}}, guest);
    CMD(SetRenderTargets, 2, 1, (uintptr_t)&color, (uintptr_t)&ptr, 0, 0);
    uint32_t region[6] = {0, 0, 0, 7, 8, 1};
    char rgba[16] = "rgba";
    CMD(ClearTexture, 2, (uintptr_t)texture, ptr, (uintptr_t)region, (uintptr_t)rgba, 15);
    memset(rgba, 0, 16);
    region[3] = view[4] = texture[0x28] = 0;
    nvn_resource_adapter("nvnTextureFinalize")(&(ThCtx){.x = {(uintptr_t)texture}}, guest);
    seal(2, 20);
    unsigned char builder[64] = {0};
    nvn_ops_adapter("nvnQueueInitialize")(&(ThCtx){.x = {7, (uintptr_t)builder}}, guest);
    handle = 20;
    nvn_ops_adapter("nvnQueueSubmitCommands")(&(ThCtx){.x = {7, 1, (uintptr_t)&handle}}, recycle);
    forget(20);
    nvn_ops_adapter("nvnQueueFinalize")(&(ThCtx){.x = {7}}, guest);
}
