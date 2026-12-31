"""Instrument an ignored, disposable mirror of the local row compiler and executor."""
from pathlib import Path
import subprocess
import sys


def change(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise SystemExit(f"Expected one insertion point, found {source.count(anchor)}: {anchor}")
    return source.replace(anchor, replacement)


def before(source, anchor, snippet):
    return change(source, anchor, snippet + "\n" + anchor)


def planner(s):
    s = before(s, '#include "xtx_core.h"', '#include <stdio.h>')
    s = before(s, '    int recycle, nd, nc, nr, nodes;', '    int comparisons;')
    s = before(s, '        const int *old = p->ops[j];', '        p->comparisons++;')
    s = before(s, '    if (!graph || !out', r'''    fprintf(stderr,"XTX_DIAG compile words=%d inputs=%d recycle=%d\n",size,count,recycle);''')
    return before(s, '    return pos+3*p.nodes;', r'''    fprintf(stderr,"XTX_DIAG compiled nodes=%d results=%d comparisons=%d\n",p.nodes,p.nr,p.comparisons);''')


HEADER = r'''
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define TRACE(...) fprintf(stderr,"XTX_DIAG " __VA_ARGS__)
/* One host thread, one top-level local call. Workers only increment counters. */
typedef struct {
    size_t volume, live, peak, copies, packed, flushes, gemv, gemm, syrk, repairs;
    size_t rows, chunks, gathers, entries, mapped, projections, tiles, attempted;
} diag_totals;
static diag_totals diag;
static void diag_add(size_t *v, size_t n) {
#ifdef _OPENMP
#pragma omp atomic update
#endif
    *v += n;
}
static void *diag_alloc(size_t n, size_t size) {
    void *ptr = xtx_alloc(n,size);
    diag.volume += n*size;
    diag.live += n*size;
    if (diag.live > diag.peak) diag.peak = diag.live;
    return ptr;
}
#define xtx_alloc(n,s) diag_alloc((n),(s))
#define xtx_dgemm(...) (diag_add(&diag.gemm,1),xtx_dgemm(__VA_ARGS__))
#define xtx_dgemv(...) (diag_add(&diag.gemv,1),xtx_dgemv(__VA_ARGS__))
#define xtx_dsyrk(...) (diag_add(&diag.syrk,1),xtx_dsyrk(__VA_ARGS__))
'''

START = r'''    diag = (diag_totals){0};
    TRACE("call nd=%d nc=%d nodes=%d selected=%d requested=%d grouped=%d groups=%d\n",
          nd,nc,nodes,nr,threads,codes!=NULL,G);
    int rc = reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,codes,G,1);
    TRACE("end rc=%d rows=%zu chunks=%zu gathers=%zu entries=%zu mapped=%zu projections=%zu "
          "attempted=%zu tile_rows=%zu packed=%zu copies=%zu allocated=%zu peak=%zu "
          "flushes=%zu gemv=%zu gemm=%zu syrk=%zu repairs=%zu\n",
          rc,diag.rows,diag.chunks,diag.gathers,diag.entries,diag.mapped,diag.projections,
          diag.attempted,diag.tiles,diag.packed,diag.copies,diag.volume,diag.peak,
          diag.flushes,diag.gemv,diag.gemm,diag.syrk,diag.repairs);
    return rc;'''

INPUTS = r'''    TRACE("pass n=%lld use_dense=%d results=%d\n",(long long)n,use_dense,nr);
    for (int k=0; k<nr; k++) {
        const int *r = results + XTX_RESULT_WORDS*k;
        TRACE("result k=%d node=%d left=%d right=%d root=%d\n",k,r[0],r[1],r[2],r[3]);
    }
    for (int j=0; j<nd; j++) if (p.use.design[j]) {
        int projections=0, products=0;
        for (int i=0; i<nodes; i++) if (p.use.live[i] &&
            (ops[3*i]==XTX_EXPR_ETA || ops[3*i]==XTX_EXPR_QUAD) && ops[3*i+1]==j) projections++;
        for (int k=0; k<nr; k++) if (results[XTX_RESULT_WORDS*k+1]==j ||
                                           results[XTX_RESULT_WORDS*k+2]==j) products++;
        TRACE("design j=%d dense=%d p=%d projections=%d products=%d\n",
              j,d[j].matrix!=NULL,d[j].p,projections,products);
    }'''

ROUTES = r'''    for (int k=0; k<nr; k++) {
        static const char *const names[] = {"complete","copy","dense_score","mapped","general"};
        TRACE("route k=%d name=%s weights=%d acc_words=%lld\n",k,names[p.route[k]],p.weights[k]!=NULL,
              (long long)(p.offset[k+1]-p.offset[k]));
    }
    TRACE("workspace workers=%d block=%d replicas=%d acc_bytes=%zu expr_stack=%zu\n",
          T,block,len ? T : 0,(size_t)T*len*sizeof(long double),(size_t)T*XTX_EXPR_MAX*EXPR_ROWS*sizeof(double));'''


def executor(s):
    s = before(s, 'struct xtx_tiles {', HEADER)
    s = change(s, '    return reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,codes,G,1);', START)
    s = before(s, '    /* Select BLAS from the operands', INPUTS)
    s = before(s, '    row_panel *panels = xtx_alloc', ROUTES)
    s = before(s, '    void *mark = xtx_mark();', '    size_t live = diag.live;')
    s = change(s, '    return done && xtx_core_all_finite(out,(xtx_len)d->p*d->p);',
               r'''    diag.live = live;
    int accepted = done && xtx_core_all_finite(out,(xtx_len)d->p*d->p);
    TRACE("weighted n=%lld p=%d retry=%d\n",(long long)d->n,d->p,!accepted);
    return accepted;''')
    s = before(s, '    int t, T = xtx_reduce_threads(threads,size,size,0)', r'''    TRACE("projection n=%d p=%d\n",n,p);''')
    s = before(s, '    xtx_dgemv("N",n,p,1,X,n,v,1,0,out,1);',
               r'''    TRACE("validation workers=%d\n",T);''')
    s = before(s, '            check_product(d+a,d+b,NULL,out[k]);',
               r'''            TRACE("blas k=%d name=%s\n",k,a==b ? "syrk" : "gemm");''')
    s = before(s, '        *cell = (double)(sum+error);', '        diag.repairs++;')
    s = before(s, '    if (a->design) xtx_core_numeric_block(a->design,first,m,m,X);',
               '    diag_add(&diag.packed,(size_t)m*a->p*sizeof(double));')
    s = before(s, '        xtx_dgemm("T","N",j+width,width,m,1,X,ld',
               '        diag_add(&diag.packed,(size_t)m*width*sizeof(double));')
    s = before(s, '    job J = {&a,w};', r'''    TRACE("tiles workers=%d n=%lld block=%d panel_bytes=%zu extra_acc_bytes=%zu\n",
          T,(long long)a.n,a.rows,(size_t)T*size*sizeof(double),
          (size_t)(T-1)*((G ? ng : 0)+(B ? nh : 0)+nm)*sizeof(double));''')
    s = before(s, '        xtx_sums_add(&w->sums,m);', '''        diag_add(&diag.tiles,m);
        if (w->sums.every && w->sums.rows+m >= w->sums.every) diag_add(&diag.flushes,1);''')
    s = before(s, '            const row_panel *x = panels+a;', '            diag_add(&diag.projections,m);')
    s = before(s, '        for (int j = 0; j < p->nd; j++) if (p->gather[j]) {',
               '''        diag_add(&diag.rows,m);
        diag_add(&diag.chunks,1);''')
    s = before(s, '            row_panel *x = panels+j;', '''            diag_add(&diag.gathers,m);
            size_t entries = 0;''')
    s = before(s, '                if (!x->count) continue;', '''                for (int t=0; t<x->active; t++) {
                    const row_column *c = x->columns+t;
                    if (!c->index) entries += m;
                    else {
                        diag_add(&diag.packed,m*sizeof(int));
                        for (int i=0; i<m; i++) entries += c->index[i] >= c->full;
                    }
                }
                diag_add(&diag.mapped,entries);
                entries = 0;''')
    s = before(s, '                if (!xtx_core_all_finite(x->value+start,x->count[i]))',
               '                entries += x->count[i];')
    s = before(s, '        }\n        if (!evaluate_chunk(p,panels,at,m,tmp,v))',
               '''            diag_add(&diag.entries,entries);
            diag_add(&diag.packed,m*sizeof(int)+entries*(sizeof(double)+sizeof(int)));''')
    s = before(s, '            if (p->route[k] == COPY_ROWS) {', '            diag_add(&diag.attempted,m);')
    s = before(s, '                memcpy(target+at,v[r[3]],m*sizeof(double));',
               '                diag_add(&diag.copies,m*sizeof(double));')
    s = before(s, '        int ok = 1, again = 0, worker;', '        int team = 1;')
    s = before(s, '            int rc = run_rows(&p,local,part[t],first,end,block,retry,replay);',
               '''#ifdef _OPENMP
            if (!worker) team = omp_get_num_threads();
#endif''')
    s = before(s, '        if (!ok || (again && replay)) return 0;', r'''        TRACE("scan replay=%d team=%d ok=%d again=%d\n",replay,team,ok,again);
        if (again) for (int k=0; k<nr; k++) if (wide[k]) TRACE("retry k=%d\n",k);''')
    return s


def main():
    root = Path(__file__).resolve().parents[3]
    if len(sys.argv) not in (2,3):
        raise SystemExit("Pass a disposable .arch/.../src/core directory and optionally a revision.")
    rev = subprocess.check_output(["git","rev-parse","--verify","--end-of-options",
                                   (sys.argv[2] if len(sys.argv)==3 else "HEAD")+"^{commit}"],
                                  cwd=root,text=True).strip()
    target = Path(sys.argv[1]).resolve(strict=True)
    if not target.is_relative_to(root / ".arch") or target.parts[-2:] != ("src", "core"):
        raise SystemExit("Only a disposable .arch/.../src/core directory is allowed.")
    edits = {}
    for name, transform in (("plan.c", planner), ("tiles.c", executor)):
        path = target / name
        if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
            raise SystemExit(f"Expected a private regular copy of {name}")
        subprocess.run(["git", "check-ignore", "-q", str(path.relative_to(root))], cwd=root, check=True)
        original = subprocess.check_output(["git","show",rev+":c/src/"+name], cwd=root)
        if path.read_bytes() != original:
            raise SystemExit(f"Expected an unmodified copy of {name} matching c/src")
        edits[path] = transform(original.decode())
    for path, text in edits.items():
        path.write_text(text)


if __name__ == "__main__":
    main()

