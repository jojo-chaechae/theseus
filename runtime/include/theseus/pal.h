// The runtime platform layer (PAL): what the core runtime and source platform packs need from the
// host OS beyond C and POSIX threads. One implementation per host OS family in runtime/pal/; the
// builder compiles the one for the target and defines its THESEUS_PAL_<NAME> macro:
//   posix  Linux (and later macOS, Android)
//   orbis  PS4, as a payload of the console's ELF loader
#pragma once
#include <stddef.h>
#include <stdint.h>

// The host page size: the unit of pal_map_fixed and of memory protection. 4 KiB on Linux x86-64,
// 16 KiB on the PS4, Apple arm64 and some Android devices. Guest pages are 4 KiB, so code that maps
// or protects guest ranges rounds to this, never to 4096.
size_t pal_page_size(void);

// Maps [addr, addr + size) read-write and zero-filled at exactly addr, failing instead of replacing
// a mapping already there. addr and size are multiples of the page size. Returns 0 or an errno
// value.
int pal_map_fixed(uint64_t addr, uint64_t size);

// Address-keyed waiting (Linux futex, FreeBSD umtx): pal_wait sleeps while *addr == expected, at
// most timeout_ns (negative: no limit). Returns 0 when woken (spuriously too), or EAGAIN (the value
// differed), ETIMEDOUT or EINTR. pal_wake wakes up to n waiters on addr (INT32_MAX: all).
int pal_wait(uint32_t *addr, uint32_t expected, int64_t timeout_ns);
void pal_wake(uint32_t *addr, int32_t n);

// The host pc in a signal handler's ucontext, or 0 where the PAL cannot tell.
uint64_t pal_fault_pc(const void *ucontext);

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
