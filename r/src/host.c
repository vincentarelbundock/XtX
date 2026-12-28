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
#ifndef _WIN32
# include <dlfcn.h>
#endif
#include <stdarg.h>
#include <stdio.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include "xtx_core.h"
#ifndef FCONE
# define FCONE
#endif

void (*const xtx_check_interrupt)(void) = R_CheckUserInterrupt;

/* The threads of R's BLAS. OpenBLAS has builds with threads of their own
   (libopenblas0-pthread on Debian and Ubuntu): it does not know that it is
   called from a parallel region of OpenMP, and every worker would start
   them for each block of rows. Without its functions, or with a build with
   OpenMP threads, which the core keeps to one, nothing is done. R calls the
   core from one thread, and the regions are not nested. */
static void (*blas_set_threads)(int);
static int (*blas_get_threads)(void);

/* Called when the package is loaded: R's BLAS is loaded with R. */
void xtx_find_blas_threads(void)
{
#ifndef _WIN32
    int (*kind)(void);
    /* (through object pointers: ISO C has no cast to a function pointer) */
    *(void **) &kind = dlsym(RTLD_DEFAULT, "openblas_get_parallel");
    *(void **) &blas_get_threads = dlsym(RTLD_DEFAULT, "openblas_get_num_threads");
    *(void **) &blas_set_threads = dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
    /* 0: sequential, 1: its own threads, 2: OpenMP */
    if (!kind || !blas_get_threads || !blas_set_threads || kind() != 1) blas_set_threads = NULL;
#endif
}

static int blas_saved, blas_limited;

static void blas_one_thread(int one)
{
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

/* For the tests: the threads of the BLAS and how many times a kernel has
   kept it to one since the last call, or NULL if it is not controlled. */
SEXP xtx_blas_state(void)
{
    if (!blas_set_threads) return R_NilValue;
    SEXP out = allocVector(INTSXP, 2);
    INTEGER(out)[0] = blas_get_threads();
    INTEGER(out)[1] = blas_limited;
    blas_limited = 0;
    return out;
}

void *xtx_alloc(size_t n, size_t size)
{
    return (void *) R_alloc(n, size);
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
    F77_CALL(dgemm)(transa, transb, &m, &n, &k, &alpha, A, &lda, B, &ldb,
		    &beta, C, &ldc FCONE FCONE);
}

void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy)
{
    F77_CALL(dgemv)(trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy FCONE);
}

void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc)
{
    F77_CALL(dsyrk)(uplo, trans, &n, &k, &alpha, A, &lda, &beta, C, &ldc FCONE FCONE);
}

double xtx_ddot(int n, const double *x, int incx, const double *y, int incy)
{
    return F77_CALL(ddot)(&n, x, &incx, y, &incy);
}

void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    F77_CALL(dtrmm)(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb
		    FCONE FCONE FCONE FCONE);
}
