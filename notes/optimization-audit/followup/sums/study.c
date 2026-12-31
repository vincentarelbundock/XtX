/* Exercise the shared accumulator through selected Gram and structured
   grouped sums. All alternatives share the same compiled update loops. */
#include "xtx_core.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <string.h>

void (*const xtx_check_interrupt)(void) = NULL;
void (*const xtx_blas_threads)(int) = NULL;
void xtx_error(const char *msg, ...) { fprintf(stderr, "%s\n",msg); abort(); }
static void *objects[4096];
static size_t bytes[4096], live, peak;
static int used;
void *xtx_alloc(size_t n, size_t size) {
    assert(used<4096);
    objects[used]=malloc(n ? n*size : 1);
    assert(objects[used]);
    live += (bytes[used] = n*size);
    if (live>peak) peak=live;
    return objects[used++];
}
void *xtx_mark(void) { return &objects[used]; }
void xtx_release(void *p) {
    while (&objects[used] != p) { free(objects[--used]); live -= bytes[used]; }
}

#define NP 6
#define REPS 7
static const char *names[NP]={"128","16","off","block","sqrt","bygroup"};
static int policy, groups, workers, tables;
static size_t extra;
static int chunk;
double choose(double interval,double rows,double cells,double work) {
    workers++;
    double step = interval;
    if (policy==1) step=16*cells/fmax(1,work);
    if (policy==2) step=rows;
    if (policy==3) step=BLOCK;
    if (policy==4) step=sqrt(rows*cells/fmax(1,work));
    if (policy==5) step=sqrt(rows*groups);
    step=ceil(fmax(1,step/BLOCK))*BLOCK;
    if (step<rows) { tables++; extra+=(size_t)cells*sizeof(double); }
    chunk=(int)step;
    return step;
}
static uint64_t state;
static unsigned draw(void) {
    state = state * UINT64_C(6364136223846793005)+1;
    return (unsigned)(state>>32);
}
static int compare(const void *p,const void *q) {
    double x=*(const double*)p,y=*(const double*)q;
    return (x>y)-(x<y);
}

typedef __float128 wide;
static wide mag(wide a) { return a<0 ? -a : a; }
static const char *patterns[]={"decimal","positive","signed","cancel","late"};
static const char *layouts[]={"balanced","clustered","skew"};
static const char *kernels[]={"gram","gsum","factor"};
static void run(int op,int n,int a,int b,int G,int layout) {
    state=42; groups=G;
    int *g=xtx_alloc(n,sizeof(int)), *count=xtx_alloc(G,sizeof(int));
    int *occ=xtx_alloc(G,sizeof(int)), *level=xtx_alloc(n,sizeof(int));
    int p=a>b?a:b, size=op ? p+1+(op==2?b:0) : a*b, total=G*size;
    double *w=xtx_alloc(n,sizeof(double)), *o=xtx_alloc(total,sizeof(double));
    double *x=xtx_alloc((size_t)n*p,sizeof(double));
    int *cols=xtx_alloc(p,sizeof(int));
    sterm *terms=xtx_alloc(p+1,sizeof(sterm));
    for(int i=0;i<n;i++) {
        int key=layout==1?(int)((long long)i*G/n):i%G;
        if(layout==2 && i>=G && draw()%10) key=0;
        g[i]=key+1;
    }
    if(layout!=1) for(int i=n-1;i>0;i--) {
        int j=draw()%(i+1), t=g[i]; g[i]=g[j]; g[j]=t;
    }
    memset(count,0,G*sizeof(int));
    for(int i=0;i<n;i++) { count[g[i]-1]++; level[i]=1+(draw()%b); }
    for(int j=0;j<p;j++) {
        cols[j]=j;
        double *z=x+(size_t)n*j;
        for(int i=0;i<n;i++) z[i]=j==0?1.0:(draw()&1?1.0:-1.0)*ldexp(1,(int)(draw()%3)-1);
        xtx_core_term_begin(terms+j,j,1,1,xtx_alloc(1,xtx_core_term_store(1)));
        xtx_core_term_numeric(terms+j,j,z,1);
        xtx_core_term_end(terms+j);
    }
    sctx S={n,p,p,terms};
    if(op==2) {
        int *map=xtx_alloc(b,sizeof(int));
        for(int j=0;j<b;j++) map[j]=j;
        xtx_core_term_begin(terms+p,p,b,1,xtx_alloc(1,xtx_core_term_store(1)));
        xtx_core_term_factor_map(terms+p,p,1,level,0,map,b,b);
        xtx_core_term_end(terms+p);
        S.nt++; S.p+=b;
    }
    if(op) assert(xtx_core_gsum_rows(&S)==size);
    xtx_jrows J;
    xtx_jrows_init(&J,xtx_rows_new(&S,XTX_ROWS_SEQUENTIAL,NAN),NULL,0,NULL,NULL,0);
    wide *ref=xtx_alloc(G*3,sizeof(wide)), *mass=xtx_alloc(G*3,sizeof(wide));
    int idx[3]={0,op?p:a-1,size-1};
    if(op==1) idx[1]=p/2;
    const int *cg=g;
    size_t base=live;
    void *mark=xtx_mark();
    for(int pattern=0;pattern<5;pattern++) {
        memset(occ,0,G*sizeof(int));
        memset(ref,0,3*G*sizeof(wide)); memset(mass,0,3*G*sizeof(wide));
        for(int i=0;i<n;i++) {
            int c=g[i]-1, pos=occ[c]++, m=count[c];
            if(pattern==0) w[i]=.1;
            else if(pattern==1) w[i]=ldexp(1.0+draw()*0x1p-32,(int)(draw()%17)-8);
            else if(pattern==2) w[i]=draw()*0x1p-31-1+(i%2047)*0x1p-52;
            else w[i]=m==1?1.0:pos==m-1?-0x1p54:pos==(pattern==3?0:m-2)?0x1p54:1.0;
            for(int k=0;k<3;k++) {
                int j=idx[k], h=3*c+k;
                double z=!op ? x[(j%a)*n+i]*x[(j/a)*n+i] :
                    j==0?1.0:j<=p?x[(j-1)*n+i]:(level[i]==b);
                wide r=(wide)(w[i]*z);
                ref[h]+=r; mass[h]+=mag(r);
            }
        }
        for(int nt=1;nt<=2;nt++) {
            double times[NP][REPS];
            int reps=pattern==1?REPS:0;
            for(int rep=0;rep<=reps;rep++) for(int order=0;order<NP;order++) {
                policy=(order+rep)%NP;
                peak=base; workers=0; tables=0; extra=0;
                double t0=omp_get_wtime();
                if(op) {
                    memset(o,0,total*sizeof(double));
                    xtx_core_struct_gsum(&S,1,&cg,&G,w,nt,&o);
                } else xtx_rows_gram_sel(&J,cols,a,NULL,cols,b,NULL,n,w,g,G,nt,o);
                xtx_release(mark);
                double dt=(omp_get_wtime()-t0)*1000.;
                assert(workers>=1 && workers<=nt && live==base);
                if(rep) times[policy][rep-1]=dt;
                if(rep!=reps) continue;
                double scaled=0,absmax=0,first=0;
                int lost=0;
                for(int c=0;c<G;c++) for(int k=0;k<3;k++) {
                    int h=3*c+k;
                    double result=o[c*size+idx[k]];
                    assert(isfinite(result));
                    wide err=mag((wide)result-ref[h]);
                    double rel=mass[h]?(double)(err/mass[h])/DBL_EPSILON:0.;
                    assert(rel<=n && (mass[h] || !err));
                    if(rel>scaled) scaled=rel;
                    if(err>absmax) absmax=(double)err;
                    if(!k && err>first) first=(double)err;
                    if(!k && ref[h] && !result) lost++;
                }
                if(reps) qsort(times[policy],reps,sizeof(double),compare);
                printf("%s,%d,%d,%d,%d,%s,%s,%d,%d,%s,%d,%d,%zu,%zu,%.9g,%.9g,%.9g,%d,",
                    kernels[op],n,a,b,G,layouts[layout],patterns[pattern],nt,workers,names[policy],
                    chunk,tables,extra,peak-base,scaled,absmax,first,lost);
                if(reps) printf("%.7g",times[policy][reps/2]);
                printf("\n");
            }
        }
    }
    xtx_release(objects);
    fprintf(stderr,"%s n=%d a=%d b=%d g=%d layout=%s complete\n",kernels[op],n,a,b,G,layouts[layout]);
}
int main(void) {
    puts("kernel,n,a,b,groups,layout,weights,requested,workers,policy,last_interval,tables,merge_bytes,scratch_bytes,max_scaled_eps,max_abs,weight_error,weight_lost,median_ms");
    for(int l=0;l<3;l++) {
        run(0,262144,8,8,1024,l);
        run(0,262144,8,16,257,l);
        run(1,524288,8,1,8192,l);
        run(2,524288,8,8,2048,l);
    }
    run(0,262145,8,8,1024,0);
    run(0,1048576,4,4,1,0);
    run(0,65536,32,32,1,0);
    run(0,65536,32,32,32,2);
    run(1,524288,32,1,64,2);
    run(1,524288,8,1,65536,0);
    run(2,1048576,8,8,1,0);
    return 0;
}
