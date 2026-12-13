// The runtime ABI shared by lifted code, the core runtime and source platform packs.
// The context layout is mirrored in crates/gir/src/abi.rs (Ctx, loc_off).
#pragma once
#include <stddef.h>
#include <stdint.h>

// Bumped on any change to ThCtx, the rt_* entry points or the symbols the builder emits;
// must equal gir::abi::ABI_VERSION.
#define THESEUS_ABI_VERSION 5

typedef struct ThCtx {
    uint64_t x[31];   // 0
    uint64_t sp;      // 248
    uint64_t pc;      // 256: last known guest pc (svc, trap); the target for rt_interp_enter
    uint8_t n, z, c, v; // 264..267
    uint32_t pad0;    // 268
    uint64_t tpidr;   // 272: TPIDR_EL0
    uint64_t tpidrro; // 280: TPIDRRO_EL0
    uint64_t excl_addr;   // 288: exclusive monitor address, all ones when clear
    uint64_t excl_val[2]; // 296: the value the load-exclusive saw (low, high)
    uint32_t fpcr;    // 312
    uint32_t fpsr;    // 316
    uint64_t vreg[32][2]; // 320: V0..V31 (low, high)
} ThCtx;

_Static_assert(offsetof(ThCtx, sp) == 248, "ThCtx layout");
_Static_assert(offsetof(ThCtx, n) == 264, "ThCtx layout");
_Static_assert(offsetof(ThCtx, tpidr) == 272, "ThCtx layout");
_Static_assert(offsetof(ThCtx, tpidrro) == 280, "ThCtx layout");
_Static_assert(offsetof(ThCtx, excl_addr) == 288, "ThCtx layout");
_Static_assert(offsetof(ThCtx, fpcr) == 312, "ThCtx layout");
_Static_assert(offsetof(ThCtx, vreg) == 320, "ThCtx layout");
_Static_assert(sizeof(ThCtx) == 832, "ThCtx layout");

typedef void (*ThGuestFn)(ThCtx *);

// Called by lifted code.
ThGuestFn rt_lookup(ThCtx *c, uint64_t addr);
void rt_svc(ThCtx *c, uint32_t imm, uint64_t pc);
uint64_t rt_sysread(ThCtx *c, uint32_t reg);
void rt_syswrite(ThCtx *c, uint32_t reg, uint64_t v);
_Noreturn void rt_trap(ThCtx *c, uint64_t pc, const char *why);
// 16-byte compare-and-exchange for the interpreter: expected[2] is replaced by the old value.
void rt_cas16(void *p, uint64_t *expected, const uint64_t *desired);

// The interpreter fallback (crates/rt). rt_lookup returns rt_interp_enter, with the target in
// c->pc, for addresses that have no lifted code.
// The image is the guest ELF file's bytes, kept for the life of the program.
void rt_interp_init(const uint8_t *image, uint64_t image_size, const char *miss_log, const void *fn_table,
                    uint64_t count);
void rt_interp_enter(ThCtx *c);
// The guest function the calling thread is interpreting (innermost), or 0.
uint64_t rt_interp_current(void);

// Core helpers for platform packs.

// From now on, indirect calls and tail calls to the guest function at `addr` run `fn` instead
// (direct calls inside the guest's own code keep going to the guest function). A call already
// running finishes in the guest function. rt_lookup_guest is the guest function, replaced or not.
void rt_replace(uint64_t addr, ThGuestFn fn);
ThGuestFn rt_lookup_guest(ThCtx *c, uint64_t addr);
_Noreturn void rt_fatal(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
// Writes to stderr, as fprintf(stderr, ...) would, through write(2): the C library's stdio
// streams are not the same object on every host (the PS4's libc has its own).
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

// Runs f once, however many threads call this with the same state (zero to begin with), as
// pthread_once does; pthread_once_t is not the same object on every host.
void rt_once(int *state, void (*f)(void));

// The guest image's loaded segments (ELF p_flags: 1 X, 2 W, 4 R); returns 0 past the last.
int rt_image_segment(int i, uint64_t *vaddr, uint64_t *memsz, uint32_t *flags);

// The source platform pack's build-time settings, opaque to the core (the builder writes what
// the pack's loader produced, for example a title's process metadata).
extern const uint8_t theseus_platform_config[];
extern const uint64_t theseus_platform_config_size;

// A game pack setting: THESEUS_SET_<NAME> (name upper-cased) when set, else the pack's default.
// Stops the program when the value is not one the pack allows or the pack has no such setting.
const char *th_game_setting(const char *name);

// Guest threads. Each runs on its own host thread with its own copy of the context.
// rt_thread_spawn starts one at init->pc (through rt_lookup, so code the build did not find is
// interpreted); `data` is the pack's per-thread state, returned by rt_thread_data on that thread
// (NULL on the main thread). rt_thread_exit ends the calling spawned thread; the pack releases its
// data first.
void rt_thread_spawn(const ThCtx *init, void *data);
void *rt_thread_data(void);
_Noreturn void rt_thread_exit(void);

// Provided by the source platform pack.
void plat_start(ThCtx *c, uint64_t stack_top);
void plat_svc(ThCtx *c, uint32_t imm);
// Returns 1 and sets *out if the pack handles this system register.
int plat_sysread(ThCtx *c, uint32_t reg, uint64_t *out);
int plat_syswrite(ThCtx *c, uint32_t reg, uint64_t v);

// System register numbers (AArch64 o0:op1:CRn:CRm:op2), as the a64 front end encodes them.
enum {
    TH_SYS_FPCR = 0x5a20,
    TH_SYS_FPSR = 0x5a21,
    TH_SYS_TPIDR_EL0 = 0x5e82,
    TH_SYS_TPIDRRO_EL0 = 0x5e83,
    TH_SYS_CNTFRQ_EL0 = 0x5f00,
    TH_SYS_CNTPCT_EL0 = 0x5f01,
    TH_SYS_CNTVCT_EL0 = 0x5f02,
    TH_SYS_CTR_EL0 = 0x5801,
    TH_SYS_DCZID_EL0 = 0x5807,
};
