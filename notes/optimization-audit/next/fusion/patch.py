"""Experimental single-response-matrix output routing for a disposable R build."""
import sys
from pathlib import Path
root=Path(sys.argv[1])
def edit(name, old, new):
    p=root/name
    s=p.read_text()
    assert s.count(old)==1, old
    p.write_text(s.replace(old,new))
plan='src/core/plan.c'
edit(plan, 'int wait = 0, n = P->n;','''int wait = 0, n = P->n;
    const char *mode=getenv("FUSION");
    if (mode && !strcmp(mode,"off")) return 0;
    int force=mode && strcmp(mode,"base");''')
edit(plan, 'X->cols > X->rows / X->cols', '(!force && X->cols > X->rows / X->cols)')
edit(plan, 'xtx_len room = X->cols;', 'xtx_len room = force ? INT_MAX : X->cols;')
st='src/core/structured.c'
# Use the same moment machinery. Redirect off-diagonal output into H;
# omit response-response assembly entirely. Keep the original dense BLAS work.
s=(root/st).read_text()
a=s.index('static void gram_sum_assemble(')
b=s.index('/* X\'WX (p x p), from',a)
c=s.index('void xtx_core_struct_gram(',b)
d=s.index('/* Are two designs',c)
assembly=s[a:b].replace('gram_sum_assemble(', 'direct_assemble(').replace('double *Gout)', 'double *Gout, double *Hout, int nt)')
assembly=assembly.replace('if (!in_plan(split, s, t)) continue;', 'if (s >= nt) continue;')
assembly=assembly.replace('gram_block(A, B, s == t, !split && s != t, M, nx, xpos, Gout, (int) pa, &cwork);','''if (t >= nt) {
                sterm target = *B;
                target.off -= pa;
                gram_block(A, &target, 0, 0, M, nx, xpos, Hout, (int)pa, &cwork);
            } else gram_block(A, B, s == t, s != t, M, nx, xpos, Gout, (int)pa, &cwork);''')
call=s[c:d].replace('xtx_core_struct_gram(', 'direct_gram(').replace('double *Gout)', 'double *Gout, double *Hout)')
call=call.replace('gram_sum_assemble(&q, S.p, S.p, Gout);','''xtx_clear_output(Hout, (xtx_len) S0->p * K);
    direct_assemble(&q, S0->p, S0->p, Gout, Hout, S0->nt);''')
assert 'target.off' in assembly and 'direct_assemble' in call
(root/st).write_text(s+'\n'+assembly+call)
edit('src/structured.c','    SEXP G = PROTECT(allocMatrix(REALSXP, S.p + K, S.p + K));','''    const char *mode = getenv("FUSION");
    if (Y && mode && !strcmp(mode,"direct")) {
        extern void direct_gram(const sctx *,const double *,const double *,int,int,double *,double *);
        SEXP ans=PROTECT(allocVector(VECSXP,2));
        SEXP G=PROTECT(allocMatrix(REALSXP,S.p,S.p));
        SEXP H=PROTECT(allocMatrix(REALSXP,S.p,K));
        direct_gram(&S,w,Y,K,asInteger(nthreads_),REAL(G),REAL(H));
        SET_VECTOR_ELT(ans,0,G); SET_VECTOR_ELT(ans,1,H);
        UNPROTECT(4);
        return ans;
    }
    SEXP G = PROTECT(allocMatrix(REALSXP, S.p + K, S.p + K));''')
edit('R/graph_plan.R','    G <- xtx_response_gram(X, Y, w)','''    G <- xtx_response_gram(X, Y, w)
    if (!is.null(G)) getOption("fusion.test")(ncol(X),NCOL(Y))
    if (is.list(G)) {
        stopifnot(length(ys)==1L,ncol(parts)==1L,parts[3,1]==0)
        dimnames(G[[1]]) <- list(colnames(X),colnames(X))
        dimnames(G[[2]]) <- list(colnames(X),colnames(Y))
        return(list(c(ids[1L],parts[1L, ]), G))
    }''')
# Fourth route. Keep no dense accumulator for response rows. An unweighted
# diagonal tile ending inside the response rectangle gets a GEMM tail.
edit('src/structured.c','mode && !strcmp(mode,"direct")','mode && (!strcmp(mode,"direct") || !strcmp(mode,"trim"))')
edit(st,'int split, qa;', 'int split, qa, omit;')
edit(st,'G.split = split;','G.split = split; G.omit = 0;')
edit(st,'int m = G->split ? G->qa : qd;', 'int m = G->split ? G->qa : qd-G->omit;')
edit(st,'split ? pairs->qa : q, split ?', 'split ? pairs->qa : q-(pairs?pairs->omit:0), split ?')
edit(st,'xtx_dsyrk("U", "T", m, p->k, 1.0, a, p->lda, 1.0, out, ld);','''xtx_dsyrk("U", "T", m, p->k, 1.0, a, p->lda, 1.0, out, ld);
        if (n>m) xtx_dgemm("T","N",m,n-m,p->k,1.,a,p->lda,a+(size_t)m*p->lda,p->lda,1.,out+(size_t)ld*m,ld);''')
s=(root/st).read_text()
i=s.index('static void direct_assemble(')
s=s[:i]+s[i:].replace('ldd = split ? qa : qd;', 'ldd = qd - q->G.omit;').replace(
    'double acc, work = xtx_gram_sum_work(&q, &acc);','''if (!strcmp(getenv("FUSION"), "trim")) {
        q.G.omit = K;
        q.lg = (xtx_len)(q.P.q-K)*q.P.q;
    }
    double acc, work = xtx_gram_sum_work(&q, &acc);''')
(root/st).write_text(s)
