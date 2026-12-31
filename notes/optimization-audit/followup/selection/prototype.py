"""Patch the disposable build from run.sh. Valid only on the bounded synthetic numeric data."""
from pathlib import Path
import sys
work = Path(sys.argv[1])
assert (work/'policies.csv').exists()
rows = work/'r/src/core/rows.c'
s = rows.read_text()
def edit(old,new):
    global s
    assert s.count(old)==1
    s = s.replace(old,new)
edit('} selgram_job;', '''    double *pack;
} selgram_job;''')
edit('    const selgram *P = job->P;', '''    const selgram *P = job->P;
    if (job->pack) {
        int a = P->na, b = P->nb, triangle = P->sym && !P->w;
        double *x = job->pack + (size_t)t * BLOCK * (a + (triangle ? 0 : b));
        double *y = x + (size_t)BLOCK * a;
        while (r0 < r1 && budget > 0) {
            int k = r1-r0 < BLOCK ? (int)(r1-r0) : BLOCK;
            for (int j = 0; j < a; j++) {
                double *col = x + (size_t)BLOCK * j;
                if (P->src[j]) memcpy(col, P->src[j]+r0, k * sizeof(double));
                else for (int i=0; i<k; i++) col[i] = 1.;
                if (P->w) for (int i=0; i<k; i++) col[i] *= P->w[r0+i];
            }
            if (triangle) xtx_dsyrk("U", "T", a, k, 1., x, BLOCK, 1., o, a);
            else {
                for (int j = 0; j < b; j++) {
                    double *col = y + (size_t)BLOCK * j;
                    if (P->rhs[j]) memcpy(col, P->rhs[j]+r0, k * sizeof(double));
                    else for (int i=0; i<k; i++) col[i] = 1.;
                }
                xtx_dgemm("T", "N", a, b, k, 1., x, BLOCK, y, BLOCK, 1., o, a);
            }
            budget -= (double) a * b * k;
            r0 += k;
        }
        return r0;
    }''')
edit('selgram_job job = { &P, SA, SB, pos, val, width };','''selgram_job job = { &P, SA, SB, pos, val, width, NULL };
    if (getenv("XTX_BENCH_PACK")) {
        if (!P.src || rows || grp || na > 256 || nb > 256) xtx_error("unsupported benchmark");
        job.pack = xtx_alloc((size_t)T * BLOCK * (na + (sym && !w ? 0 : nb)), sizeof(double));
    }''')
rows.write_text(s)
