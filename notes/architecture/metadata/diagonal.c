/* Exercise a validated structured descriptor directly. The public
   bindings normally supply resolved row entries for this operation.
   See REFERENCES.md for the link command against an installed R build. */
#include <Rinternals.h>
#include "xtx_core.h"

SEXP check_diagonal(SEXP threads)
{
    const int code[] = {1, 2, 3, 1, 3, 1};
    const double signs[] = {1, 0, -1, 0, 1, -1}, x[] = {2, 4, 8, 1, 2, 3};
    const double w[] = {1, 2, 3, -2, 4, 5};
    sterm terms[2];
    for (int k = 0; k < 2; k++) {
        xtx_core_term_begin(terms+k,2*k,2,1+k,xtx_alloc(1,xtx_core_term_store(1+k)));
        xtx_core_term_factor(terms+k,0,1,code,0,signs,3,2);
        if (k) xtx_core_term_numeric(terms+k,1,x,1);
        xtx_core_term_end(terms+k);
    }
    sctx input = {.n=6,.p=4,.nt=2,.t=terms};
    xtx_scan scans[2] = {0};
    if (!xtx_core_struct_ok(&input,XTX_RED_MAX_BYTES/sizeof(double),scans))
        Rf_error("Expected a valid structured design");
    xtx_row_design d = {.n=6,.p=4,.S=&input,.validated=1,.order=XTX_ROWS_SEQUENTIAL};
    SEXP result = PROTECT(Rf_allocMatrix(REALSXP,4,2));
    xtx_reduce_diagonal(d,NULL,Rf_asInteger(threads),REAL(result));
    xtx_reduce_diagonal(d,w,Rf_asInteger(threads),REAL(result)+4);
    UNPROTECT(1);
    return result;
}
