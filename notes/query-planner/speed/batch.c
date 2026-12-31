/* Isolated two-instruction sequence for finite, ordinary double matrices.
   Keep the order of products and the residual loop fixed across all cases. */
#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>

static void program(const double *x, int n, int p, const double *y, const double *b,
                    double *r, double *out) {
    double one = 1, zero = 0;
    int inc = 1;
    F77_CALL(dgemv)("N", &n, &p, &one, x, &n, b, &inc, &zero, r, &inc FCONE);
    for (int i = 0; i < n; i++) r[i] = y[i] - r[i];
    F77_CALL(dgemv)("T", &n, &p, &one, x, &n, r, &inc, &zero, out, &inc FCONE);
}

SEXP scores(SEXP X, SEXP y, SEXP coeff, SEXP reuse) {
    if (!isReal(X) || !isMatrix(X) || !isReal(y) || TYPEOF(coeff) != VECSXP)
        error("bad input");
    int n = nrows(X), p = ncols(X), m = length(coeff);
    if (!n || !p || XLENGTH(y) != n) error("bad dimensions");
    SEXP ans = PROTECT(allocVector(VECSXP, m));
    double *shared = asLogical(reuse) ? (double *) R_alloc(n, sizeof(double)) : NULL;
    for (int i = 0; i < m; i++) {
        R_CheckUserInterrupt();
        SEXP b = VECTOR_ELT(coeff, i);
        if (!isReal(b) || XLENGTH(b) != p) error("bad beta");
        SET_VECTOR_ELT(ans, i, allocVector(REALSXP, p));
        double *r = shared ? shared : (double *) R_alloc(n, sizeof(double));
        program(REAL_RO(X), n, p, REAL_RO(y), REAL_RO(b), r, REAL(VECTOR_ELT(ans,i)));
    }
    UNPROTECT(1);
    return ans;
}
