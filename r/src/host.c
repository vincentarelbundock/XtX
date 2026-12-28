/*
 *  xtx: the host hooks of the C core (core/xtx_core.h) for R.
 *
 *  Scratch memory is R_alloc()'s (freed when the .Call returns), errors
 *  are R errors, and the BLAS is R's.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#define USE_FC_LEN_T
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

/* R's BLAS has no portable way to set its own threads: only a BLAS with
   OpenMP threads is kept to one, by the core. */
void (*const xtx_blas_threads)(int one) = NULL;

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
