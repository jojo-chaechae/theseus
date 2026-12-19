// The runtime platform layer (PAL): what the core runtime and source platform packs need from the
// host OS. One implementation per host OS family in runtime/pal/; the builder compiles the one for
// the target and defines its THESEUS_PAL_<NAME> macro:
//   posix  Linux (and later macOS, Android)
//   orbis  PS4, as an ELF-loader payload or an installed application
//
// Outside the PAL, runtime C uses only what means the same on every host: the C library's string,
// memory, formatting and environment functions, setjmp, POSIX threads (not pthread_once, whose
// object differs in size), and the file calls whose arguments do (read, write, pread, pwrite,
// ftruncate, close, mkdir, rmdir, unlink, rename, access with F_OK). Every call whose constants or
// structures differ between hosts (mappings, opening and inspecting files, directories, clocks,
// signals, error numbers) goes through here. The ps4 target compiles with the OpenOrbis headers, which carry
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

// The host stack size for threads that run guest code (guest calls are host calls, so guest
// recursion runs on it): large where address space costs nothing until touched (64 MiB on Linux),
// smaller where reserving it counts against the process's memory.
size_t pal_thread_stack_size(void);

// Maps size bytes read-write and zero-filled anywhere; NULL when it cannot.
void *pal_map(size_t size);

// Unmaps [addr, addr + size) (page multiples); what in it was not mapped stays unmapped.
void pal_unmap(uint64_t addr, uint64_t size);

// Bumped whenever the PAL unmaps host pages (decommit): translations cached against
// host addresses (the GNM backend's guest() cache, its prefault memo) validate
// against this together with the pack's GPU page-table generation. Decommitted
// pages must not be handed to the GPU from a stale cache.
extern uint64_t pal_maps_generation;

// Makes memory from pal_map_fixed in [addr, addr + size) present before a system call or a device
// (the GPU) reads or writes it. Hosts that commit such memory on first touch only from a fault
// handler need this; elsewhere it does nothing.
void pal_prefault(const void *addr, uint64_t size);

// Anonymous shared memory: pal_shm_new makes size bytes (a page multiple), zero-filled, and returns
// a handle or -1 (pal_errno says why); pal_map_shared maps all of it read-write, at exactly *addr
// (failing instead of replacing a mapping, as pal_map_fixed) or, when *addr is 0, anywhere, which
// it stores in *addr. Every mapping of one object shows the same bytes. Returns 0 or the host's
// error number.
int pal_shm_new(uint64_t size);
int pal_map_shared(int shm, uint64_t size, uint64_t *addr);

// Maps a file read-only for the life of the program. Returns 0 or the host's error number.
int pal_map_file(const char *path, const uint8_t **data, size_t *size);

// The calling thread's last error (errno) in the values of the C headers runtime C is compiled
// with, which their E* constants name: the PS4's libraries set FreeBSD's, which differ from the
// headers' (Linux's) past 34, so the PAL translates them; one it has no translation for reads as
// EIO. (strerror is the host's: on the PS4 it words a value past 34 as FreeBSD's.)
int pal_errno(void);

// Opens a file: read-only, read-write, or created read-write (failing with EEXIST if it exists)
// with permissions mode. Close-on-exec. Returns a descriptor, or -1 (pal_errno says why).
enum { PAL_OPEN_READ, PAL_OPEN_READ_WRITE, PAL_OPEN_CREATE_NEW };
int pal_open(const char *path, int how, int mode);

// What is at a path or descriptor, and its size in bytes. pal_stat follows symbolic links unless
// follow is 0 (a link is then PAL_OTHER). PAL_NONE: nothing, or an error (pal_errno says which).
enum { PAL_NONE, PAL_FILE, PAL_DIR, PAL_OTHER };
int pal_stat(const char *path, int follow, uint64_t *size);
int pal_fstat(int fd, uint64_t *size);

// A directory's entries, "." and ".." among them, in no order: pal_dir_open returns NULL on
// failure (pal_errno says why); pal_dir_next returns each name in turn, valid until the next call,
// then NULL.
void *pal_dir_open(const char *path);
const char *pal_dir_next(void *dir);
void pal_dir_close(void *dir);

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

// A handler for SIGUSR1 (a debugging aid: `kill -USR1` asks for a report), where the host has the
// signal; elsewhere nothing.
void pal_on_user_signal(void (*handler)(int));

#if defined(THESEUS_PAL_ORBIS)
// report gets the interrupted pc and, when the pc is in system code, a guess at the program's
// call into it (the first word on the stack that points into the program's code; 0 if none).
void pal_on_profile_signal(void (*report)(uint64_t pc, uint64_t top));
#endif

// Shared libraries by name, for optional features (codecs): pal_dlopen returns NULL where the
// library is missing or the host cannot load libraries (the PS4's ELF loader); pal_dlsym returns
// NULL for a missing symbol.
void *pal_dlopen(const char *name);
void *pal_dlsym(void *lib, const char *symbol);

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
