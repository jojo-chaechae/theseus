// Recorded NVN calls. Scalar operands use the guest ABI. The visitor supplies the owned
// payload for immediate arguments in place of the original guest pointers.
#pragma once
#include "nvn.h"

#define NVN_COMMANDS(X) \
    X(Barrier) X(BindBlendState) X(BindChannelMaskState) X(BindColorState) X(BindDepthStencilState) \
    X(BindMultisampleState) X(BindPolygonState) X(BindProgram) X(BindSeparateSampler) \
    X(BindSeparateTexture) X(BindStorageBuffer) X(BindStorageBuffers) X(BindTexture) X(BindTextures) \
    X(BindTexturesDeferred) X(BindUniformBuffer) X(BindUniformBuffers) X(BindVertexAttribState) \
    X(BindVertexBuffer) X(BindVertexBuffers) X(BindVertexStreamState) X(BindImage) X(BindImages) \
    X(BindSeparateTextures) X(BindSeparateSamplers) X(CallCommands) X(CopyCommands) \
    X(ClearColor) X(ClearColori) X(ClearColorui) X(ClearDepthStencil) X(ClearTexture) X(ClearBuffer) \
    X(CopyBufferToBuffer) X(CopyBufferToTexture) X(CopyTextureToBuffer) X(CopyTextureToTexture) \
    X(DispatchCompute) X(DispatchComputeIndirect) X(DrawArrays) X(DrawArraysInstanced) X(DrawElements) \
    X(DrawElementsBaseVertex) X(DrawElementsInstanced) X(DrawArraysIndirect) X(DrawElementsIndirect) \
    X(ReportCounter) X(ReportValue) X(ResetCounter) X(RestoreZCullData) X(SaveZCullData) X(SetBlendColor) \
    X(SetConservativeRasterEnable) X(SetDepthBounds) X(SetDepthClamp) X(SetDepthRange) X(SetDepthRanges) \
    X(SetLineWidth) X(SetPointSize) X(SetPolygonOffsetClamp) X(SetRasterizerDiscard) X(SetRenderEnable) \
    X(SetRenderEnableConditional) X(SetRenderTargets) X(SetSamplerPool) X(SetScissor) X(SetScissors) \
    X(SetShaderScratchMemory) X(SetStencilMask) X(SetStencilRef) X(SetStencilValueMask) X(SetTexturePool) \
    X(SetTiledCacheAction) X(SetTiledCacheTileSize) X(SetViewport) X(SetViewports) X(SignalEvent) \
    X(UpdateUniformBuffer) X(WaitSync) X(FenceSync) X(SetPrimitiveRestart) X(DiscardColor) X(DiscardDepthStencil) \
    X(SetCopyRowStride) X(SetCopyImageStride)

#define NVN_ENUM(name) NVN_##name,
typedef enum { NVN_COMMANDS(NVN_ENUM) NVN_Gap, NVN_EndRecording } NvnOpcode;
#undef NVN_ENUM

typedef struct {
    NvnOpcode code;
    uint32_t size;
    uint64_t pc, x[7]; // x1..x7
    uint32_t s[4]; // s0..s3
} NvnCommand;

// Guest cursors before and after a change outside an observed command.
typedef struct {
    uint64_t command, control;
} NvnCursors;

typedef struct {
    NvnCursors before, after;
    NvnOpcode next;
} NvnGap;

typedef struct {
    uint64_t revision;
    uint32_t count, stride;
    unsigned char stages[6 * 24];
    // A single-stage program's workgroup size and shared memory bytes, from its control
    // section (README.md): a compute program's.
    uint32_t local_size[3], shared_size;
    uint32_t constants; // its constant pool's offset in its data
} NvnProgram;

typedef struct {
    NvnImage image;
    int32_t region[6];
} NvnRegion;

typedef void (*NvnVisit)(void *, const NvnCommand *, const void *);
void nvn_walk(const NvnLog *log, NvnVisit visit, void *state);
const char *nvn_command_name(NvnOpcode code);
// Live logs, their bytes, sealed handles and handles sealed again over an older log.
void nvn_log_counts(uint64_t out[4]);
