
/* Experimental, appended to the disposable copy of rows.c. One design,
   one ready stage, ordinary bounded inputs. No callbacks from workers. */
#include "../structured.h"
enum action { ONE, INPUT, DOT, QUAD, SUB, MUL, CROSS, DIAG, GRAM, GROUP, TOTAL };
typedef struct {
    int op, a, b;
    const double *x;
    double *out, **partial;
    xtx_len len;
    xtx_sums *sums;
} op_node;
typedef struct {
    xtx_rows *X;
    int numeric;
    int count, batch, **cols, **off;
    double **vals, **reg;
    op_node *code;
    const int *by;
} qstage;

/* Same instructions, alternative physical layout. A second panel is
   reused for all matrix products. Never overwrite the common input. */
static void dense_action(qstage *s, op_node *d, int n, xtx_len base,
                         double *X, double *a, double *r, double *out)
{
    int p=s->X->p;
    double *tmp=X+(xtx_len)n*p;
    switch(d->op) {
    case DOT: xtx_dgemv("N",n,p,1,X,n,d->x,1,0,r,1); break;
    case CROSS: xtx_dgemv("T",n,p,1,X,n,a,1,1,out,1); break;
    case GRAM:
        if (s->code[d->a].op==ONE) xtx_dsyrk("U","T",p,n,1,X,n,1,out,p);
        else {
            for(int j=0; j<p; j++) for(int i=0; i<n; i++) tmp[j*n+i]=X[j*n+i]*a[i];
            xtx_dgemm("T","N",p,p,n,1,X,n,tmp,n,1,out,p);
        }
        break;
    case QUAD:
        xtx_dgemm("N","N",n,p,p,1,X,n,d->x,p,0,tmp,n);
        xtx_zero(r,n);
        for(int j=0; j<p; j++) for(int i=0; i<n; i++) r[i]+=tmp[j*n+i]*X[j*n+i];
        break;
    case DIAG:
        for(int j=0; j<p; j++) {
            double z=0;
            for(int i=0; i<n; i++) z+=X[j*n+i]*a[i]*X[j*n+i];
            out[j]+=z;
        }
        break;
    case GROUP:
        for(int j=0; j<p; j++) for(int i=0; i<n; i++)
            out[j+(xtx_len)p*(s->by[base+i]-1)]+=X[j*n+i]*a[i];
        break;
    }
}

static void query_batch(void *context, int t, xtx_len start, xtx_len end, int first, int last)
{
    qstage *s = context;
    int p = s->X->p, B = s->batch, *idx = s->cols[t], *off = s->off[t];
    double *val = s->vals[t], *reg = s->reg[t];
    if (first) for (int k = 0; k < s->count; k++) {
        op_node *d = &s->code[k];
        if (d->len) xtx_zero(d->partial[t], d->len);
    }
    for (xtx_len base = start; base < end;) {
        int n = end-base < B ? (int)(end-base) : B;
        for (int k = 0; k < s->count; k++) if (s->code[k].len)
            n = (int)xtx_sums_room(s->code[k].sums+t,n);
        off[0] = 0;
        if (s->numeric) xtx_core_numeric_block(&s->X->design,base,n,n,val);
        else for (int i = 0; i < n; i++)
            off[i+1] = off[i] + row_entries(s->X,base+i,0,idx+off[i],val+off[i]);
        /* Each live scalar gets one panel slot. Terminals write into
           worker-local reductions or disjoint slices of a row result. */
        for (int k = 0; k < s->count; k++) {
            op_node *d = &s->code[k];
            double *r = reg+(xtx_len)B*k, *a = reg+(xtx_len)B*d->a, *b = reg+(xtx_len)B*d->b;
            double *out = d->len ? d->partial[t] : NULL;
            if (s->numeric && (d->op==DOT || d->op==QUAD || (d->op>=CROSS && d->op<=GROUP)))
                dense_action(s,d,n,base,val,a,r,out);
            else switch (d->op) {
            case ONE: for (int i=0; i<n; i++) r[i]=1; break;
            case INPUT: memcpy(r,d->x+base,n*sizeof(double)); break;
            case SUB: for (int i=0; i<n; i++) r[i]=a[i]-b[i]; break;
            case MUL: for (int i=0; i<n; i++) r[i]=a[i]*b[i]; break;
            case DOT:
                for (int i=0; i<n; i++) {
                    double z=0;
                    for (int j=off[i]; j<off[i+1]; j++) z+=val[j]*d->x[idx[j]];
                    r[i]=z;
                }
                break;
            case QUAD:
                for (int i=0; i<n; i++) r[i]=quad_row(idx+off[i],val+off[i],off[i+1]-off[i],d->x,p);
                break;
            case TOTAL: for (int i=0; i<n; i++) *out+=a[i]; break;
            case CROSS: case GROUP:
                for (int i=0; i<n; i++) {
                    double *o=out+(d->op==GROUP ? (xtx_len)p*(s->by[base+i]-1) : 0);
                    for (int j=off[i]; j<off[i+1]; j++) o[idx[j]]+=val[j]*a[i];
                }
                break;
            case DIAG:
                for (int i=0; i<n; i++) for (int j=off[i]; j<off[i+1]; j++)
                    out[idx[j]]+=(val[j]*a[i])*val[j];
                break;
            case GRAM:
                for (int i=0; i<n; i++) for (int j=off[i]; j<off[i+1]; j++) {
                    double *o=out+(xtx_len)p*idx[j], w=val[j]*a[i];
                    for (int u=off[i]; u<=j; u++) o[idx[u]]+=val[u]*w;
                }
                break;
            }
            if (d->len) xtx_sums_add(d->sums+t,n);
            else if (d->out) memcpy(d->out+base,r,n*sizeof(double));
        }
        base+=n;
    }
    if (last) for (int k=0; k<s->count; k++) if (s->code[k].len) xtx_sums_end(s->code[k].sums+t);
}

/* Each instruction has opcode, left, right, emit. One payload per
   instruction. The private test driver supplies small finite designs. */
SEXP study_query(SEXP design, SEXP instructions, SEXP payload, SEXP groups,
                 SEXP levels_, SEXP workers, SEXP panel)
{
    sctx X;
    PROTECT(build_sctx(&X,design));
    int p=X.p, N=length(payload), L=asInteger(levels_);
    xtx_len n=X.n;
    if (p<1 || n<1 || N<1 || N>INT_MAX/4 || L<1 || TYPEOF(groups)!=INTSXP ||
        XLENGTH(groups)!=n || TYPEOF(instructions)!=INTSXP || XLENGTH(instructions)!=4*N ||
        TYPEOF(payload)!=VECSXP) error("bad stage");
    qstage s={0};
    s.X=xtx_rows_new(&X,XTX_ROWS_SEQUENTIAL,NA_REAL);
    s.count=N;
    s.code=xtx_alloc(N,sizeof(op_node));
    SEXP ans=PROTECT(allocVector(VECSXP,N));
    xtx_len len=0;
    for (int k=0; k<N; k++) {
        const int *x=INTEGER(instructions)+4*k;
        op_node *d=s.code+k;
        *d=(op_node){.op=x[0],.a=x[1],.b=x[2]};
        if (x[0]<ONE || x[0]>TOTAL || x[1]<0 || x[2]<0 || x[1]>=N || x[2]>=N) error("bad opcode");
        if (x[0]>=SUB && (x[1]>=k || s.code[x[1]].len)) error("bad operand");
        if ((x[0]==SUB || x[0]==MUL) && (x[2]>=k || s.code[x[2]].len)) error("bad operand");
        if (x[0]==INPUT || x[0]==DOT || x[0]==QUAD) {
            SEXP v=VECTOR_ELT(payload,k);
            if (TYPEOF(v)!=REALSXP || XLENGTH(v)!=(x[0]==INPUT?n:x[0]==DOT?p:(xtx_len)p*p)) error("bad data");
            d->x=REAL(v);
        }
        if (x[0]==GROUP && !s.by) {
            s.by=INTEGER(groups);
            for (xtx_len i=0; i<n; i++) if (s.by[i]<1 || s.by[i]>L) error("bad group");
        }
        if (x[0]>=CROSS) d->len=x[0]==TOTAL ? 1 : (xtx_len)p*(x[0]==GRAM?p:x[0]==GROUP?L:1);
        len+=d->len;
        if (x[3] || d->len) {
            SET_VECTOR_ELT(ans,k,allocVector(REALSXP,d->len ? d->len : n));
            d->out=REAL(VECTOR_ELT(ans,k));
        }
    }
    double work=s.X->scan_work+N;
    int T=xtx_reduce_threads(asInteger(workers),n,n*work,len);
    s.numeric=asInteger(panel)==2;
    for (int k=0; k<X.nt; k++) if (X.t[k].nf) s.numeric=0;
    int B=asInteger(panel) ? dense_block_rows(n,p) : 1;
    s.batch=B;
    s.cols=xtx_alloc(T,sizeof(int *)); s.vals=xtx_alloc(T,sizeof(double *));
    s.reg=xtx_alloc(T,sizeof(double *)); s.off=xtx_alloc(T,sizeof(int *));
    for (int t=0; t<T; t++) {
        s.cols[t]=s.numeric ? NULL : xtx_alloc((size_t)B*p,sizeof(int));
        s.vals[t]=xtx_alloc((size_t)B*p*(1+s.numeric),sizeof(double));
        s.reg[t]=xtx_alloc((size_t)B*N,sizeof(double));
        s.off[t]=xtx_alloc(B+1,sizeof(int));
    }
    for (int k=0; k<N; k++) {
        op_node *d=s.code+k;
        if (!d->len) continue;
        d->partial=xtx_chunk_acc(d->out,T,d->len);
        d->sums=xtx_sums_new(n,T,work,d->partial,d->len);
    }
    xtx_reduce_batches(n,T,1,1,work,query_batch,&s);
    for (int k=0; k<N; k++) {
        op_node *d=s.code+k;
        if (!d->len) continue;
        xtx_combine(d->partial,T,d->len);
        if (d->op==GRAM) mirror_gram(d->out,p,1);
    }
    setAttrib(ans,install("workers"),ScalarInteger(T));
    UNPROTECT(2);
    return ans;
}
