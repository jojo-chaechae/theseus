# Game pack: The Legend of Zelda: Breath of the Wild

Program 01007ef00011e000. Supported build: 1.6.0 (main build ID `cd57b23fa4bbad65803d9788c01821ee`,
loaded at 0x8006000 in Theseus's layout). Addresses below are main-relative offsets, as in
`game.pack`; names follow the zeldaret/botw decompilation (made against 1.5.0).

## Dynamic frame rate (`fps`)

`THESEUS_SET_FPS=original` keeps the game's own pacing; the default, `dynamic`, runs at the host
display's refresh rate when the CPU and GPU keep up, and scales game time by the measured frame
time ([src/fps.c](src/fps.c)).

How the game paces itself:

- `ksys::frm::Framework` (instance pointer at main+0x1e44c30; vtable main+0x1d20ab0) keeps the
  present interval in a helper at +0x228. Vtable slot 0x130 (main+0x11269b8) sets it: the helper
  stores min(requested, base) at helper+0x1c, then the presenter at framework+0x130 records it
  at +0xa0 and calls `nvnWindowSetPresentInterval`. Slot 0x138 (main+0x1126af4) reads it back;
  slot 0x140 (main+0x1126afc) stores a dynamic-interval flag at framework+0x264.
- The per-frame update at main+0x1280f80 sets the interval through slot 0x130 when an interval
  override is active (it is, at 2, all through play), then passes slot 0x138's value to
  `ksys::VFR::updateInterval` (main+0x151d3d0).
- `ksys::VFR` (0x160 bytes): +0x28 interval changed (u8), +0x29 override active (u8), +0x2c
  override, +0x30 new ratio (f32), +0x34 interval A, +0x38 interval B, +0x3c ratio A, +0x40
  ratio B, +0x78/+0x80 per-core time multipliers (count, pointer), +0x150 base interval (2),
  +0x154 frame rate (30), +0x158 frame time (1/30 s). `updateInterval(this, interval)` takes the
  override when active, else the argument; when that is non-zero and differs from interval A it
  stores it there and sets the ratio to interval / base interval, otherwise it reuses +0x30. The
  ratio scales every per-core delta (delta frames = multiplier x ratio, delta time = delta frames
  x frame time).

The hooks: on entry to slot 0x130, the requested interval becomes 1 and vi starts ticking at the
host refresh rate; on entry to `updateInterval`, +0x30 is set to (time since the last call) /
frame time, clamped to [0.1, 1], and +0x34 to the interval the function will compare against, so
it applies that ratio.

## PS4 scene transition

The 1.6.0 opening can present at 60 FPS yet still fail during the transition around frames
3,480–3,600. Check the application log, the driver breadcrumb and the kernel log together.
With OpenGNM `e992657` and vulkan-ps4 `bc29a12`, the last reported frame was 3,480.
The application exited with code 70 at `vkAllocateDescriptorSets`. The driver reported
a full low-address arena and an 8,192-byte request for a 4,176-byte descriptor table.
There was no GPU protection fault in that run, which ended before the earlier fault point.

The renderer keeps six command slots and grows each slot's descriptor storage in batches
of 256 sets. With the internal ring taking 1 MiB of the driver's 64 MiB arena, 8 KiB blocks
leave room for 8,064 tables, or 31 complete batches. A synthetic host allocation run
reproduced that limit. Use the next scene and sustained frame output to check allocator
changes on hardware.

With vulkan-ps4 `e9d094e`, the same 4,176-byte tables use 4,352-byte blocks. A host test
with the 1 MiB ring reserved verified 15,179 tables (59 full batches). The next console run
also included the previously missing fragment shader. The allocator error did not recur.
The last reported frame was 3,480. The driver completed flip label 3,566 and timed out
waiting for 3,567. The kernel reported `GPU_FAULT_SUBMITDONE_TIMEOUT_IN_RUN_ASYNC`.

The runtime skipped a compute dispatch because its shader was missing. The installed
compiler failed the workgroup memory limit check. An isolated build with the local
opengnm-psbc workgroup limit change compiled the missing shader for both GPU modes.
On a repeat launch of the same package with only that binary added, the runtime logged
no missing shader, but the same kernel timeout occurred at flip label 3,561 waiting for
3,562. Supplying the compute shader alone did not fix the timeout. Flip labels identify
the last completed presentation, not the draw or dispatch responsible for the stall.
