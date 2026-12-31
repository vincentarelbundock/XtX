/* R timing adapter for types.c. Only the small validated benchmark shapes. */
#include <stdint.h>
#include <R.h>
#include <Rinternals.h>

#include <omp.h>
int pack(const double *, int, int, int, uint64_t *);
void gram(const uint64_t *, int, int, int, double *);

SEXP bit_gram(SEXP X, SEXP bits, SEXP threads)
{
    int n = nrows(X), p = ncols(X), b = asInteger(bits);
    if (!isReal(X) || !isMatrix(X) || n > 100003 || p > 256 || b < 1 || b > 4)
        error("invalid benchmark input");
    omp_set_num_threads(asInteger(threads));
    uint64_t *buf = (uint64_t *) R_alloc(((n+63)/64)*p*b, sizeof(uint64_t));
    if (!pack(REAL(X), n, p, b, buf)) error("unrepresentable entry");
    SEXP G = PROTECT(allocMatrix(REALSXP, p, p));
    gram(buf, n, p, b, REAL(G));
    UNPROTECT(1);
    return G;
}
