// Source platform pack "switch1": declarations shared by the OS layer's files.
//   horizon.c  title settings, address space, process start, memory and info SVCs, SVC dispatch
//   kernel.c   kernel objects and handles, threads, synchronization, events
//   ipc.c      HIPC / CMIF messages, sessions and domains
//   sm.c       the service manager and the list of services
#pragma once
#include "theseus/pal.h"
#include "theseus/rt.h"

#include <pthread.h>
#include <stdint.h>

// ---- results -------------------------------------------------------------------------------
// Horizon results: module | description << 9. Kernel (module 1) results first.
enum {
    RC_SUCCESS = 0,
    RC_INVALID_SIZE = 0xca01,
    RC_INVALID_ADDRESS = 0xcc01,
    RC_OUT_OF_MEMORY = 0xd001,
    RC_OUT_OF_HANDLES = 0xd201,
    RC_INVALID_CURRENT_MEMORY = 0xd401,
    RC_INVALID_MEMORY_REGION = 0xdc01,
    RC_INVALID_PRIORITY = 0xe001,
    RC_INVALID_CORE = 0xe201,
    RC_INVALID_HANDLE = 0xe401,
    RC_INVALID_COMBINATION = 0xe801,
    RC_INVALID_NEW_MEMORY_PERMISSION = 0xd801,
    RC_TIMED_OUT = 0xea01,
    RC_CANCELLED = 0xec01,
    RC_OUT_OF_RANGE = 0xee01,
    RC_INVALID_ENUM = 0xf001,
    RC_INVALID_STATE = 0xfa01,
};

// Horizon's pseudo-handles.
enum {
    H_CURRENT_THREAD = 0xffff8000,
    H_CURRENT_PROCESS = 0xffff8001,
};

// ---- title settings ----------------------------------------------------------------------
// theseus_platform_config, written by the loader (packs/source/switch1/src/title.rs,
// Title::platform_config).
typedef struct {
    char magic[4]; // "TSW1"
    uint32_t version;
    uint64_t program_id;
    uint32_t main_stack_size;
    uint8_t main_priority, main_core, address_space, is_64bit;
    uint32_t system_resource_size;
    uint32_t pad;
    uint64_t nvn_bootstrap; // nvnBootstrapLoader, or 0 when no module exports it
    // nvnPrivate0, or 0: the driver's flag that lets a title's inlined command buffer calls
    // write commands themselves instead of calling the driver.
    uint64_t nvn_private0;
} Config;
_Static_assert(sizeof(Config) == 48, "Config layout");

extern Config cfg;
extern const char *const svc_names[0x80];

// Stops the program naming the SVC and its arguments (`what` adds detail, may be NULL).
_Noreturn void unimplemented(ThCtx *c, uint32_t imm, const char *what);
uint64_t new_tls(void);
// Install NVN wrappers and optional call timing (nvn_trace.c).
void nvn_start(void);
uint64_t tick(void);
// Watch a fresh mapping for writes (write_watch.c).
void write_watch_add(uint64_t addr, uint64_t size);
// Before moving pages: the kernel refuses to move watched ones.
void write_watch_remove(uint64_t addr, uint64_t size);
// The written page ranges of [addr, addr + size) since the last scan of each page, as up to `max`
// start and end pairs in `out` (more are merged into the last), marking them unwritten again.
// -1 when some page is not watched: treat the whole range as written.
long write_watch_scan(uint64_t addr, uint64_t size, uint64_t *out, long max);

// ---- kernel objects ------------------------------------------------------------------------
// One kernel lock (klock) guards every object, the handle table and every wait. A waiting thread
// sleeps on its own condition variable; whoever ends its wait signals it.

enum { K_THREAD = 1, K_EVENT_R, K_EVENT_W, K_SESSION, K_TRANSFER_MEMORY, K_SHARED_MEMORY };

typedef struct SObj SObj;
typedef struct KObj KObj;

// A domain: objects reached through one session (and its clones) by id = index + 1.
struct Domain {
    SObj **objs;
    int n, refs;
};

struct KObj {
    int type;
    int refs;
    const char *label; // what made it, for the wait dump (kill -USR1)

    // K_THREAD
    uint64_t tid;
    int32_t prio, core;
    uint64_t affinity;
    uint64_t tls;
    ThCtx init;
    int started, exited;
    pthread_cond_t cond;
    int waiting;        // in a wait; cleared by end_wait or the timeout
    int wait_kind;      // W_*
    uint32_t wait_rc;
    uint64_t wait_seq;  // FIFO order among waiters of equal priority
    uint64_t key, addr; // condition variable key; mutex or arbiter address
    uint32_t tag;       // the value this thread writes into a mutex it is given
    KObj *lock_owner;   // W_LOCK: the thread holding the mutex
    KObj **sync;        // W_SYNC: the objects waited on
    int nsync;
    int sync_cancel;    // CancelSynchronization pending
    ThCtx *ctx;         // the live context, as of the last svc
    int pause_req;      // SetThreadActivity(paused): park at the next svc boundary
    int parked, in_svc; // parked in a safepoint; between a svc's entry and exit safepoints
    pthread_cond_t pcond;
    // Temporary profiling: wall time not blocked in a kernel wait or sleep.
    uint64_t perf_start_ns, perf_blocked_ns, perf_block_since, perf_prev_active_ns;

    // K_EVENT_R: signaled; K_EVENT_W: peer is the readable end
    int signaled;
    KObj *peer;

    // K_TRANSFER_MEMORY: addr (above) and size; K_SHARED_MEMORY: size, the host's shared memory
    // object (pal_shm_new), the services' view of it, and where the title maps a copy of it, if it
    // maps one (0: it maps none, or maps the object itself)
    uint64_t size;
    int shm;
    void *view;
    uint64_t mirror;

    // K_SESSION: the object a plain session talks to, or its domain (shared by its clones)
    SObj *obj;
    struct Domain *dom;
};

extern pthread_mutex_t klock;

// Registers the main thread; SIGUSR1 then prints every thread's wait to stderr.
void kernel_start(uint32_t *main_handle);
void dump_waits(int sig); // kernel.c: SIGUSR1 handler, also the input script's dump verb
KObj *self(void);
// Called with klock held.
uint32_t handle_new(KObj *o);
KObj *handle_get(uint32_t h);
void obj_release(KObj *o);
uint32_t handle_open(KObj *o); // handle_new, taking klock
// A new shared memory object (one reference, no handle) and the services' zeroed view of it.
KObj *shmem_new(uint64_t size, void **view);
// Writes len bytes at off into a shared memory object. Services write only through here (they read
// their view directly): where the title's mapping of the object cannot share the host's pages
// (larger host pages than Horizon's 4 KiB, and an address or size not a multiple of them), it is a
// copy, which this keeps current. An aligned 4- or 8-byte store is a single store; every store is
// ordered after the writes before it (release), as the counters and sequence numbers the services
// publish need.
void shmem_store(KObj *o, uint64_t off, const void *src, size_t len);
// Readable end of a new event (one reference, no handle). event_signal and event_clear are
// called with klock held.
KObj *event_new(const char *label);
void event_signal(KObj *readable);
void event_clear(KObj *readable);

// SVC handlers in kernel.c.
void svc_create_thread(ThCtx *c);
void svc_set_thread_activity(ThCtx *c);
void svc_get_thread_context(ThCtx *c);
// Called around every svc: a paused thread parks at these.
void kernel_svc_enter(ThCtx *c);
void kernel_svc_leave(void);
void svc_start_thread(ThCtx *c);
_Noreturn void svc_exit_thread(void);
void svc_sleep_thread(ThCtx *c);
void svc_thread_query(ThCtx *c, int which);
void svc_set_thread_priority(ThCtx *c);
void svc_set_thread_core_mask(ThCtx *c);
void svc_close_handle(ThCtx *c);
void svc_arbitrate_lock(ThCtx *c);
void svc_arbitrate_unlock(ThCtx *c);
void svc_wait_process_wide_key(ThCtx *c);
void svc_signal_process_wide_key(ThCtx *c);
void svc_wait_for_address(ThCtx *c);
void svc_signal_to_address(ThCtx *c);
void svc_wait_synchronization(ThCtx *c);
void svc_cancel_synchronization(ThCtx *c);
void svc_create_event(ThCtx *c);
void svc_signal_event(ThCtx *c);
void svc_clear_event(ThCtx *c);
void svc_reset_signal(ThCtx *c);
void svc_create_transfer_memory(ThCtx *c);

int perf_active(void);
void perf_sample_here(const char *name);
int perf_main_thread(void);
void perf_note_svc(uint32_t imm, uint64_t wall_ns, uint64_t block_ns);
void perf_note_yield(uint64_t ns);
void perf_note_block(uint64_t ns);
void perf_ipc_note(const char *name, uint64_t ns);
void perf_ipc_dump(void);
void perf_nv_note(int dev, uint32_t group, uint32_t nr, uint64_t ns);
void perf_nv_lock_note(uint64_t ns);
void perf_gpu_queue_note(uint64_t ns);
void perf_nv_dump(void);
void perf_nvn_note(const char *name, uint64_t ns);
void perf_nvn_dump(void);

// ---- IPC -----------------------------------------------------------------------------------

typedef struct {
    uint64_t addr, size;
} Buf;

// One request as a service sees it, and the reply it builds.
typedef struct Req {
    uint32_t cmd;
    const uint8_t *in; // the payload after the CMIF header
    uint32_t in_size;
    uint64_t pid;
    uint32_t copy_h[8], move_h[8], in_obj[8];
    int ncopy, nmove, nin_obj;
    Buf x[16], a[16], b[16], c[16];
    int nx, na, nb, nc;

    uint32_t rc;
    uint8_t out[0x100];
    uint32_t out_size;
    uint32_t out_copy[8], out_move[8];
    int nout_copy, nout_move;
    SObj *out_obj[8];
    int nout_obj;
    struct Domain *dom; // the session's domain, if it has one
} Req;

typedef void (*Handler)(SObj *self, Req *r);

// A service object: what a session (or a domain entry) talks to.
struct SObj {
    const char *name;
    Handler handle;
    void *state;
    int refs;
};

SObj *sobj_new(const char *name, Handler h, void *state);
uint32_t session_new(SObj *o); // a handle to a new session to o

// Request helpers for services.
uint32_t in_u32(Req *r, uint32_t off);
uint64_t in_u64(Req *r, uint32_t off);
void *out_reserve(Req *r, uint32_t size); // zeroed, 4-byte aligned in the payload
void out_u32(Req *r, uint32_t v);
void out_u64(Req *r, uint64_t v);
void out_object(Req *r, SObj *o);
SObj *in_object(Req *r, int i); // the i-th object the request passes (a domain id or a session)
void out_copy_handle(Req *r, uint32_t h);
void out_move_handle(Req *r, uint32_t h);
// The buffer a "auto select" parameter uses: the A/B buffer if it has a size, else X/C.
Buf buf_in(Req *r, int i);
Buf buf_out(Req *r, int i);
_Noreturn void unknown_cmd(SObj *self, Req *r);

// THESEUS_DOCKED=1: the console reports docked mode and a 1920x1080 display (the title renders larger).
int console_docked(void);
#define DISPLAY_WIDTH (console_docked() ? 1920u : 1280u)
#define DISPLAY_HEIGHT (console_docked() ? 1080u : 720u)
#define OPERATION_MODE (console_docked() ? 1 : 0)

void svc_connect_to_named_port(ThCtx *c);
void svc_send_sync_request(ThCtx *c, uint64_t msg, uint32_t handle);

// The path of a file the builder wrote next to the guest image (srv_fs.c): romfs.bin, fonts.bin.
void beside_image(char *out, size_t size, const char *name);

// The account the title was started with (srv_am.c; acc reports the same).
extern const uint64_t switch1_user_id[2];

// A new layer on the default display (srv_vi.c); am creates the title's.
uint64_t vi_layer_new(void);
// How many frames the title has queued to vi since it started.
uint64_t vi_frames(void);
// For a game pack whose title paces itself by measured frame time: vi's display thread ticks
// (signals vsync, shows a frame) at the host display's refresh rate from now on, not 60 Hz.
void vi_follow_host_refresh(void);

// The GPU (rt/src/gpu.rs): gpu_queue copies a submission's GPFIFO entries and returns; the GPU
// thread decodes them in order and the render thread runs them, reaching `inc` increments of syncpoint `id`
// (nvdrv_syncpt_reach) once their work is done. gpu_queued counts the submissions
// queued since boot; gpu_wait_run waits until the first n have run (their work is recorded for
// the host GPU). gpu_translate (srv_nvdrv.c) is the guest memory behind a GPU address range; an
// unmapped one stops the program. gpu_mapped is how much of a range, up to size, one mapping
// holds from va (0: va is unmapped). Both are called with the page table held still:
// gpu_maps_read(1) takes it for reading, gpu_maps_read(0) lets it go. gpu_maps_generation
// changes (atomically) whenever the page table does.
void gpu_queue(const uint64_t *entries, uint32_t n, uint32_t syncpt, uint32_t inc);
uint64_t gpu_queued(void);
void gpu_wait_run(uint64_t n);
void gpu_maps_read(int lock);
void nvdrv_syncpt_reach(uint32_t id, uint32_t inc);
void perf_note_fence(uint64_t ns);
void *gpu_translate(uint64_t va, uint64_t size);
// (horizon.c) Copies a live normal region under the mapping lock, returning 0 if not copied.
int gpu_copy_normal(void *dst, uint64_t addr, uint64_t size);
uint64_t gpu_mapped(uint64_t va, uint64_t size);
extern uint64_t gpu_maps_generation;
// The mapping that holds va (out: GPU start, GPU end, host start); 0 if va is unmapped.
int gpu_mapping(uint64_t va, uint64_t out[3]);
// Whether any GPU mapping covers part of the host range [cpu, cpu + size).
int gpu_maps_host(uint64_t cpu, uint64_t size);

// The guest memory behind an nvmap handle and its size (srv_nvdrv.c); 0 when it has none.
uint64_t nvmap_address(uint32_t id, uint64_t *size);

// The display (packs/source/switch1/rt): shows a frame on vi's display thread, polls the window
// on the ticks between, and reads the keyboard that stands in for player 1's controller.
void switch1_display_frame(const void *mem, uint64_t size, uint32_t width, uint32_t height, uint32_t pitch,
                           uint32_t layout, uint32_t block_height_log2, uint64_t format, const int32_t crop[4],
                           uint32_t transform);
void switch1_display_poll(void);
// The window display's refresh rate in mHz; 0 when unknown or there is no window.
uint32_t switch1_display_refresh_mhz(void);
uint64_t switch1_input(int32_t sticks[4]);

// sm.c and the services it lists (srv_*.c)
SObj *sm_open(void);
SObj *srv_lm_open(void);
SObj *srv_apm_open(void);
SObj *srv_appletoe_open(void);
SObj *srv_aoc_open(void);
SObj *srv_pctl_open(void);
SObj *srv_nvdrv_open(void);
SObj *srv_time_open(void);
SObj *srv_fs_open(void);
SObj *srv_acc_open(void);
SObj *srv_set_open(void);
SObj *srv_hid_open(void);
SObj *srv_vi_open(void);
SObj *srv_pl_open(void);
SObj *srv_nifm_open(void);
SObj *srv_ectx_open(void);
SObj *srv_prepo_open(void);
SObj *srv_nfp_open(void);
SObj *srv_hwopus_open(void);
SObj *srv_bsd_open(void);
SObj *srv_ssl_open(void);
// Audio output (sink.c): frames of interleaved 16-bit samples; sink_queued is the frames put and
// not yet played.
typedef struct Sink Sink;
Sink *sink_open(uint32_t rate, uint32_t channels);
void sink_put(Sink *s, const int16_t *samples, uint32_t frames);
uint32_t sink_queued(Sink *s);

SObj *srv_audren_open(void);
SObj *srv_audout_open(void);
SObj *srv_mm_open(void);
