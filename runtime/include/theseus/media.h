// Device output for runtimes built without the desktop window and audio libraries.
#pragma once
#include <stdint.h>

// One display thread. Rows of RGBA8, with pitch in bytes. Returns 0 for headless hosts.
int pal_media_available(void);
int pal_video_present(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t pitch);
