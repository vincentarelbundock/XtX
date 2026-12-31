/* Experiment only. Compare a fresh, exact factor partition against the
   ordinary full Gram. Both use the same arithmetic after row preparation. */
#include <stdlib.h>
static int factor_gram(const sctx *S, const double *w, int nthreads, double *out)
{
    xtx_partition g = xtx_factor_groups(S);
    if (!g.count) return 0;
    const int *input[SMAXC], *collapsed[SMAXC];
    int used = 0;
    sctx A = *S;
    A.n = g.count;
    A.t = xtx_alloc(A.nt, sizeof(sterm));
    for (int t = 0; t < S->nt; t++) {
        const sterm *src = S->t + t;
        sterm *term = A.t + t;
        *term = *src;
        if (!src->nf) continue;
        term->code = xtx_alloc(src->nf, sizeof(int *));
        for (int j = 0; j < src->nf; j++) {
            int k = 0;
            while (k < used && input[k] != src->code[j]) k++;
            if (k == used) {
                int *codes = xtx_alloc(A.n, sizeof(int));
                for (xtx_len i = 0; i < A.n; i++) codes[i] = src->code[j][g.first[i]-1];
                input[used] = src->code[j];
                collapsed[used++] = codes;
            }
            term->code[j] = collapsed[k];
        }
    }
    double *mass = xtx_alloc(A.n, sizeof(double));
    xtx_zero(mass, A.n);
    for (xtx_len i = 0; i < S->n; i++) mass[g.map[i]-1] += w ? w[i] : 1.;
    run_gram(&A, mass, 0, 0, nthreads, A.p, A.p, out, NULL, NULL, NULL);
    return 1;
}
