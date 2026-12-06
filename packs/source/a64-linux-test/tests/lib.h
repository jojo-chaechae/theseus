// Minimal freestanding support for the differential tests (no libc).
#pragma once
typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;
typedef signed char i8;

void put(const char *s);
void put_u64(u64 v);
void put_i64(i64 v);
void put_hex(u64 v);
void nl(void);
void mix(u64 v);
void report(const char *what);
u64 opaque(u64 v);
void *memcpy(void *d, const void *s, u64 n);
void *memset(void *d, int c, u64 n);
int memcmp(const void *a, const void *b, u64 n);
u64 strlen(const char *s);
extern u64 checksum;
