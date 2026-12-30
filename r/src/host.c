/*
 *  xtx: the host hooks of the C core (core/xtx_core.h) for R.
 *
 *  Scratch memory is R_alloc()'s (freed when the .Call returns), errors
 *  are R errors, and the BLAS is R's.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#ifndef _GNU_SOURCE
# define _GNU_SOURCE  /* RTLD_DEFAULT */
#endif
#define USE_FC_LEN_T
#ifdef _WIN32
# define WIN32_LEAN_AND_MEAN
# include <windows.h>
#else
# include <dlfcn.h>
#endif
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include "xtx_core.h"
#include "xtx_accelerate.h"
#ifndef FCONE
# define FCONE
#endif

void (*const xtx_check_interrupt)(void) = R_CheckUserInterrupt;

/* The threads of R's BLAS. OpenBLAS has builds with threads of their own
   (libopenblas0-pthread on Debian and Ubuntu, or an OpenBLAS put in the
   place of Rblas.dll on Windows): it does not know that it is called from a
   parallel region of OpenMP, and every worker would start them for each
   block of rows. Without its functions, or with a build with OpenMP
   threads, which the core keeps to one, nothing is done. R calls the core
   from one thread, and the regions are not nested. Apple's Accelerate, if R
   uses it, is in xtx_accelerate.h. */
static void (*blas_set_threads)(int);
static int (*blas_get_threads)(void);

static void *blas_symbol(const char *name)
{
#ifdef _WIN32
    HMODULE lib = GetModuleHandleA("Rblas.dll");
    return lib ? (void *) GetProcAddress(lib, name) : NULL;
#else
    return dlsym(RTLD_DEFAULT, name);
#endif
}

/* Called when the package is loaded: R's BLAS is loaded with R. */
void xtx_find_blas_threads(void)
{
    int (*kind)(void);
#ifdef __APPLE__
    /* R uses Accelerate if its dgemm() is there: other packages can load the
       library too. */
    void (*dgemm)(void) = (void (*)(void)) F77_NAME(dgemm);
    Dl_info info;
    if (dladdr(*(void **) &dgemm, &info) && info.dli_fname && strstr(info.dli_fname, "vecLib"))
	accelerate_find(RTLD_DEFAULT);
#endif
    /* (through object pointers: ISO C has no cast to a function pointer) */
    *(void **) &kind = blas_symbol("openblas_get_parallel");
    *(void **) &blas_get_threads = blas_symbol("openblas_get_num_threads");
    *(void **) &blas_set_threads = blas_symbol("openblas_set_num_threads");
    /* 0: sequential, 1: its own threads, 2: OpenMP */
    if (!kind || !blas_get_threads || !blas_set_threads || kind() != 1) blas_set_threads = NULL;
}

static int blas_saved, blas_limited;

static void blas_one_thread(int one)
{
    accelerate_region(one);
    if (!blas_set_threads) return;
    if (one) {
	blas_saved = blas_get_threads();
	if (blas_saved > 1) {
	    blas_set_threads(1);
	    blas_limited++;
	}
    } else if (blas_saved > 1) {
	blas_set_threads(blas_saved);
    }
}

void (*const xtx_blas_threads)(int one) = blas_one_thread;

/* For the tests: the threads of the BLAS (2 for any number of Accelerate's)
   and whether a kernel has kept it to one since the last call (above 0), or
   NULL if it is not controlled. */
SEXP xtx_blas_state(void)
{
#ifdef __APPLE__
    if (accelerate_set) {
	SEXP state = allocVector(INTSXP, 2);
	INTEGER(state)[0] = accelerate_get() == ACCELERATE_ONE_THREAD ? 1 : 2;
	INTEGER(state)[1] = atomic_exchange(&accelerate_used, 0);
	return state;
    }
#endif
    if (!blas_set_threads) return R_NilValue;
    SEXP out = allocVector(INTSXP, 2);
    INTEGER(out)[0] = blas_get_threads();
    INTEGER(out)[1] = blas_limited;
    blas_limited = 0;
    return out;
}

/* R_alloc() aligns for doubles only. An element with a long double needs 16
   bytes on most platforms, and its size is then a multiple of 16: allocate
   one more element and start at the first aligned address. */
void *xtx_alloc(size_t n, size_t size)
{
    if (size == 0 || size % 16) return (void *) R_alloc(n, size);
    char *p = R_alloc(n + 1, size);
    return (void *) (p + (16 - (uintptr_t) p % 16) % 16);
}

void *xtx_mark(void)
{
    return vmaxget();
}

void xtx_release(void *mark)
{
    vmaxset(mark);
}

void xtx_error(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    Rf_error("%s", buf);
}

void xtx_dgemm(const char *transa, const char *transb, int m, int n, int k,
	       double alpha, const double *A, int lda, const double *B, int ldb,
	       double beta, double *C, int ldc)
{
    int threads = accelerate_begin();
    F77_CALL(dgemm)(transa, transb, &m, &n, &k, &alpha, A, &lda, B, &ldb,
		    &beta, C, &ldc FCONE FCONE);
    accelerate_end(threads);
}

void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy)
{
    int threads = accelerate_begin();
    F77_CALL(dgemv)(trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy FCONE);
    accelerate_end(threads);
}

void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc)
{
    int threads = accelerate_begin();
    F77_CALL(dsyrk)(uplo, trans, &n, &k, &alpha, A, &lda, &beta, C, &ldc FCONE FCONE);
    accelerate_end(threads);
}

double xtx_ddot(int n, const double *x, int incx, const double *y, int incy)
{
    int threads = accelerate_begin();
    double out = F77_CALL(ddot)(&n, x, &incx, y, &incy);
    accelerate_end(threads);
    return out;
}

void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    int threads = accelerate_begin();
    F77_CALL(dtrmm)(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb
		    FCONE FCONE FCONE FCONE);
    accelerate_end(threads);
}

void xtx_dtrsm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    int threads = accelerate_begin();
    F77_CALL(dtrsm)(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb
		    FCONE FCONE FCONE FCONE);
    accelerate_end(threads);
}

int xtx_dpotrf(const char *uplo, int n, double *A, int lda)
{
    int info, threads = accelerate_begin();
    F77_CALL(dpotrf)(uplo, &n, A, &lda, &info FCONE);
    accelerate_end(threads);
    return info;
}
