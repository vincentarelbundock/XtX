/*
 *  xtx: the threads of Apple's Accelerate, for the host hooks of the core.
 *
 *  Accelerate has threads of its own, and since macOS 15 a setting for one
 *  thread (BLASSetThreading()), which Apple recommends to programs with
 *  their own threads. Unlike that of OpenBLAS, it belongs to the thread that
 *  calls it: changed before a parallel region, it would not reach the
 *  workers. The host marks the regions with accelerate_region(), and
 *  accelerate_begin() and accelerate_end() bracket each of its BLAS calls.
 *  Included once by each host; on other systems nothing is done.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#ifndef XTX_ACCELERATE_H
#define XTX_ACCELERATE_H

#ifdef __APPLE__

#include <dlfcn.h>
#include <stdatomic.h>

/* (enum BLAS_THREADING of vecLib/thread_api.h, absent from older SDKs) */
#define ACCELERATE_ONE_THREAD 1u

static int (*accelerate_set)(unsigned int);
static unsigned int (*accelerate_get)(void);
static atomic_int accelerate_regions;  /* between the two calls of the hook */
static atomic_int accelerate_used;     /* a call was kept to one thread (for the tests) */

/* The functions, from a handle of dlopen() or RTLD_DEFAULT: absent before
   macOS 15. Returns whether they were found. */
static int accelerate_find(void *lib)
{
    int (*set)(unsigned int);
    /* (through object pointers: ISO C has no cast to a function pointer) */
    *(void **) &set = dlsym(lib, "BLASSetThreading");
    *(void **) &accelerate_get = dlsym(lib, "BLASGetThreading");
    if (set && accelerate_get) accelerate_set = set;
    return accelerate_set != NULL;
}

static inline void accelerate_region(int one)
{
    if (accelerate_set) atomic_fetch_add(&accelerate_regions, one ? 1 : -1);
}

/* The setting to give back to accelerate_end(), or -1 if it did not change. */
static inline int accelerate_begin(void)
{
    if (!accelerate_set || !atomic_load_explicit(&accelerate_regions, memory_order_relaxed)) return -1;
    unsigned int old = accelerate_get();
    if (old == ACCELERATE_ONE_THREAD || accelerate_set(ACCELERATE_ONE_THREAD)) return -1;
    if (!atomic_load_explicit(&accelerate_used, memory_order_relaxed)) atomic_store(&accelerate_used, 1);
    return (int) old;
}

static inline void accelerate_end(int old)
{
    if (old >= 0) accelerate_set((unsigned int) old);
}

#else

static inline void accelerate_region(int one) { (void) one; }
static inline int accelerate_begin(void) { return -1; }
static inline void accelerate_end(int old) { (void) old; }

#endif

#endif
