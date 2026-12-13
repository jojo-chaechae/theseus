// The runtime platform layer (PAL): what the core runtime and source platform packs need from the
// host OS. One implementation per host OS family in runtime/pal/; the builder compiles the one for
// the target and defines its THESEUS_PAL_<NAME> macro:
//   posix  Linux (and later macOS, Android)
//   orbis  PS4, as a payload of the console's ELF loader
//
// Outside the PAL, runtime C uses only what means the same on every host: the C library's string,
// memory, formatting and environment functions, write, setjmp, and POSIX threads. Every
// call whose constants or structures differ between hosts (mappings, files, clocks, signals, error
// numbers) goes through here. The ps4 target compiles with the OpenOrbis headers, which carry
// Linux values, against the console's FreeBSD-based system libraries.
#pragma once
#include <stddef.h>
#include <stdint.h>

// The host page size: the unit of pal_map_fixed and of memory protection. 4 KiB on Linux x86-64,
// 16 KiB on the PS4, Apple arm64 and some Android devices. Guest pages are 4 KiB, so code that maps
// or protects guest ranges rounds to this, never to 4096.
size_t pal_page_size(void);

// Maps [addr, addr + size) read-write and zero-filled at exactly addr, failing instead of replacing
// a mapping already there. addr and size are multiples of the page size. Returns 0 or the host's
// error number (for strerror).
int pal_map_fixed(uint64_t addr, uint64_t size);

// Maps size bytes read-write and zero-filled anywhere; NULL when it cannot.
void *pal_map(size_t size);

// Maps a file read-only for the life of the program. Returns 0 or the host's error number.
int pal_map_file(const char *path, const uint8_t **data, size_t *size);

// Monotonic time in nanoseconds.
uint64_t pal_now_ns(void);

// Wall-clock time: nanoseconds since 1970-01-01 UTC.
uint64_t pal_realtime_ns(void);

// Sleeps for ns nanoseconds, or until pal_now_ns() reaches deadline_ns; a signal does not cut
// either short.
void pal_sleep_ns(uint64_t ns);
void pal_sleep_until_ns(uint64_t deadline_ns);

// Condition variables whose timed waits measure pal_now_ns (the host's default clock for them is
// often the wall clock, and the constant that picks another differs between hosts). cond is a
// pthread_cond_t *, mutex a pthread_mutex_t * (void * here so this header needs no host header):
// pal_cond_init initializes cond; pal_cond_wait_until waits on it as pthread_cond_timedwait does,
// until pal_now_ns() reaches deadline_ns, and returns 0 when woken (or spuriously) and 1 when the
// deadline has passed.
void pal_cond_init(void *cond);
int pal_cond_wait_until(void *cond, void *mutex, uint64_t deadline_ns);

// Address-keyed waiting (Linux futex, FreeBSD umtx): pal_wait sleeps while *addr == expected, at
// most timeout_ns (negative: no limit). pal_wake wakes up to n waiters on addr (INT32_MAX: all).
enum {
    PAL_WOKEN, // woken, or spuriously: the caller checks its condition again
    PAL_AGAIN, // *addr was not expected
    PAL_TIMEDOUT,
    PAL_INTERRUPTED,
};
int pal_wait(uint32_t *addr, uint32_t expected, int64_t timeout_ns);
void pal_wake(uint32_t *addr, int32_t n);

// Memory faults (SIGSEGV, SIGBUS): report is called on the faulting thread with the address, the
// host pc (0 where the PAL cannot tell) and whether it was a bus error; then the host's default
// action runs (a crash report, under a debugger a stop). report may only use async-signal-safe
// calls.
void pal_on_fault(void (*report)(uint64_t addr, uint64_t pc, int bus));

// Ends the process with this exit code. Where the code does not reach whoever started the program
// (the PS4's ELF loader), the PAL first reports it on stderr.
_Noreturn void pal_exit(int code);

// One pointer per host thread for the core runtime's own state. The core does not use ELF TLS
// (__thread): the PS4's ELF loader does not set it up for the payload.
#if defined(THESEUS_PAL_ORBIS)
void *pal_tls(void);
void pal_set_tls(void *p);
#else
extern __thread void *pal_tls_value;
static inline void *pal_tls(void) { return pal_tls_value; }
static inline void pal_set_tls(void *p) { pal_tls_value = p; }
#endif
