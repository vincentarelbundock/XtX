/* Research harness. The unshared baseline and row kernels are in mixed.c.
   Input paths are sorted lexicographically, padded with -1. */
#include "mixed.c"

/* Reproduce the old moves with an explicit failure on nonfinite pivots.
   An exponent adjustment would be needed for subnormal rotation norms. */
static int rotate_column(double *a, int p, int from, int to)
{
    for (int j=from; j<to; j++) {
        for (int i=0; i<=j+1; i++) {
            double *v=a+(size_t)i*p+j;
            double tmp=v[0]; v[0]=v[1]; v[1]=tmp;
        }
        double *x=a+(size_t)j*p, *y=x+p;
        double r=hypot(x[j],y[j]);
        if (!isnormal(r)) return 0;
        double c=x[j]/r, s=y[j]/r;
        x[j]=r; y[j]=0;
        for (int h=j+1; h<p; h++) {
            double u=x[h], v=y[h];
            x[h]=c*u+s*v; y[h]=c*v-s*u;
            if (!isfinite(x[h]) || !isfinite(y[h])) return 0;
        }
    }
    return 1;
}

/* Each branch moves one original column to the end of the unchosen
   columns. Descendants inherit this move. Only siblings require copies. */
static int visit(int p,int w,const int *paths,int lo,int hi,int depth,
                 double *a,double *out,long long *moves)
{
    while (lo<hi && (depth==w || paths[(size_t)lo*w+depth]<0)) {
        for(int j=0; j<depth; j++)
            memcpy(out+((size_t)lo*w+j)*w,a+(size_t)(p-depth+j)*p+p-depth,
                   depth*sizeof(double));
        lo++;
    }
    while(lo<hi) {
        const int *path=paths+(size_t)lo*w;
        int col=path[depth], end=lo+1, at=col;
        while(end<hi && paths[(size_t)end*w+depth]==col) end++;
        for(int i=0; i<depth; i++) at-=path[i]<col;
        double *b=a;
        if(end<hi) {
            b+= (size_t)p*p;
            memcpy(b,a,(size_t)p*p*sizeof(double));
        }
        *moves+=p-depth-1-at;
        if(!rotate_column(b,p,at,p-depth-1)) return 0;
        if(!visit(p,w,paths,lo,end,depth+1,b,out,moves)) return 0;
        lo=end;
    }
    return 1;
}

long long shared(int p,int groups,int w,const int *paths,const double *r,
                 double *out,double *work,int threads)
{
    long long moves=0;
    int ok=1;
    #pragma omp parallel for num_threads(threads) reduction(+:moves) reduction(&:ok)
    for(int t=0;t<threads;t++) {
        double *b=work+(size_t)t*(w+1)*p*p;
        memcpy(b,r,(size_t)p*p*sizeof(double));
        ok &= visit(p,w,paths,groups*t/threads,groups*(t+1)/threads,0,b,out,&moves);
    }
    return ok ? moves : -1;
}

/* A row-major panel copies a pre-computed constant correction and adds
   its varying entries. The transpose is immediately a column-major RHS. */
void pack_tail(int start,int n,int s,int w,int first,const int *ids,
               const int *cols,const int *vars,const double **x,
               const double *base,double *panel)
{
    for(int i=start;i<start+n;i++) {
        int g=ids[i];
        size_t off=(size_t)g*w;
        double *v=panel+(size_t)(i-start)*s;
        memcpy(v,base+(size_t)g*s,s*sizeof(double));
        for(int j=0;j<w;j++) {
            int key=vars[off+j];
            if(key>0) v[cols[off+j]-first]+=x[key][i];
        }
    }
}
