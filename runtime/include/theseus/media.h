// Device output for runtimes built without the desktop window and audio libraries.
#pragma once
#include <stdint.h>

// One display thread. Rows of RGBA8, with pitch in bytes. Returns 0 for headless hosts.
int pal_media_available(void);
int pal_video_present(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t pitch);

// The GPU's mode, which compiled shaders must match: 1 on a PS4 Pro in its Pro mode, else 0.
int pal_gpu_neo(void);

// Read from a single sampling thread. Bits 0..15 in order: east, south, north, west,
// stick clicks L/R, shoulders L/R, triggers L/R, start, back, left, up, right, down.
// Axes LX, LY, RX, RY are signed, up positive, with full deflection at +/-32767.
uint32_t pal_pad_read(int32_t axes[4]);

// Interleaved signed 16-bit samples. Counts are frames at the stream's input rate.
// A null stream asks the caller to use its timed sink instead.
void *pal_audio_open(uint32_t rate, uint32_t channels);
void pal_audio_put(void *stream, const int16_t *samples, uint32_t frames, uint32_t channels);
uint32_t pal_audio_queued(void *stream);
