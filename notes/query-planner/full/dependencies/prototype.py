"""Apply to a disposable copy of r/src/core/structured.c only."""
import pathlib, sys
path = pathlib.Path(sys.argv[1])
source = path.read_text()
start = source.index('    moment_reduce(&q.S, &q.G, w, 0,')
end = source.index('    gram_sum_assemble(&q,', start)
path.write_text('#include <stdlib.h>\n' + source[:start] + """
    /* Reconstruct exact single-factor counts from required joint counts. */
    gplan *g = &q.G;
    int *parent = NULL;
    if (!w && !dest && !split && !rhs && getenv("MARGINAL")) {
        parent = xtx_alloc(g->nm + 1, sizeof(int));
        for (int i = 0; i < g->nm; i++) {
            gmoment *m = g->m + i;
            gcell *c = g->cell + m->cell;
            parent[i] = -1;
            if (m->a >= 0 || c->nf != 1) continue;
            for (int j = 0; j < g->nm; j++) {
                gmoment *p = g->m + j;
                gcell *d = g->cell + p->cell;
                if (p->a >= 0 || d->nf != 2 || (c->var[0] != d->var[0] && c->var[0] != d->var[1])) continue;
                if (parent[i] < 0 || d->len < g->cell[g->m[parent[i]].cell].len) parent[i] = j;
            }
            if (parent[i] >= 0)
                for (int k = c->from; k < c->to; k++)
                    if (g->order[k] == i) { g->order[k] = g->order[--c->to]; break; }
        }
    }
""" + source[start:end] + """
    if (parent) for (int i = 0; i < g->nm; i++) if (parent[i] >= 0) {
        gmoment *m = g->m+i, *p = g->m+parent[i];
        gcell *c = g->cell+m->cell, *d = g->cell+p->cell;
        double *z = q.ws[0].acc[0], *to = z+m->off, *from = z+p->off;
        int first = c->var[0] == d->var[0];
        for (int b = 0; b < d->nrc[1]; b++)
            for (int a = 0; a < d->nrc[0]; a++)
                to[first ? a : b] += from[b*d->nrc[0]+a];
    }
""" + source[end:])
