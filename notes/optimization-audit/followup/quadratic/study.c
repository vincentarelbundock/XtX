/* Forced routes through the shared C kernels. One process, no host binding. */
#include "xtx_core.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void (*const xtx_check_interrupt)(void) = NULL;
void (*const xtx_blas_threads)(int) = NULL;
void xtx_error(const char *fmt, ...) { fprintf(stderr, "%s\n", fmt); abort(); }

static void *arena[4096];
static size_t bytes[4096], peak;
static int used;
void *xtx_alloc(size_t n, size_t size)
{
    assert(used < 4095);
    void *p = malloc(n ? n * size : 1);
    assert(p);
    arena[used] = p;
    bytes[used+1] = bytes[used] + n * size;
    if (bytes[++used] > peak) peak = bytes[used];
    return p;
}
void *xtx_mark(void) { return arena + used; }
void xtx_release(void *mark) { while (arena + used > (void **) mark) free(arena[--used]); }

extern void openblas_set_num_threads(int);
extern void dgemm_(const char *,const char *,int *,int *,int *,double *,const double *,int *,const double *,int *,double *,double *,int *);
extern void dgemv_(const char *,int *,int *,double *,const double *,int *,const double *,int *,double *,double *,int *);
void xtx_dgemm(const char *a,const char *b,int m,int n,int k,double x,const double *A,int lda,const double *B,int ldb,double y,double *C,int ldc)
{
    dgemm_(a,b,&m,&n,&k,&x,A,&lda,B,&ldb,&y,C,&ldc);
}
void xtx_dgemv(const char *a,int m,int n,double x,const double *A,int lda,const double *B,int inc,double y,double *C,int out)
{
    dgemv_(a,&m,&n,&x,A,&lda,B,&inc,&y,C,&out);
}

static uint32_t seed = 12;
static uint32_t rng(void) { seed ^= seed << 13; seed ^= seed >> 17; return seed ^= seed << 5; }
static double draw(void) { return (double)rng()/UINT32_MAX - 0.5; }
static double ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e3*t.tv_sec + 1e-6*t.tv_nsec;
}
static int cmp(const void *a, const void *b)
{
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
enum {FACTOR, CROSS, ADD, SLOPE, MIX, NINE, TYPES=NINE};
static const char *label[] = {"factor","cross","add","slope","mixed","nine"};
static int cancellation;
static void experiment(int type, int n, int p)
{
    int two = type == ADD || type == CROSS, categorical = type <= ADD;
    int L[] = {p,1};
    if (type == CROSS) {
        int k = (int)sqrt(p);
        while (p%k) k--;
        L[0]=k; L[1]=p/k;
    }
    if (type == ADD) { L[0]=p/2; L[1]=p+1-L[0]; }
    if (type == SLOPE) L[0]=p/2;
    if (type == MIX) L[0]=p-2;
    if (type == NINE) L[0]=p-9;
    const int *codes[2];
    int *map[2];
    for (int j=0; j<=two; j++) {
        int *c=xtx_alloc(n,sizeof(int));
        for (int i=0;i<n;i++) c[i]=1+(int)(rng()%L[j]);
        codes[j]=c;
        map[j]=xtx_alloc(L[j],sizeof(int));
        for (int a=0;a<L[j];a++) map[j][a]=a-1;
    }
    int nx=type==NINE ? 9 : 2;
    double *x=xtx_alloc(n*nx,sizeof(double));
    for (int i=0;i<n*nx;i++) x[i]=draw();
    sterm terms[11];
    sctx S={n,1,1,terms};
    xtx_core_term_intercept(terms,0);
    for (int t=1;t<=(type==NINE ? 10 : 3);t++) {
        if (t>1 && (type==FACTOR || (t==3 && type==ADD))) break;
        int f=t==1 || (t==3 && (type==CROSS || type==SLOPE));
        int g=two && t>=2, num=!two && t>=2;
        int count=(f ? L[0]-1 : 1)*(g ? L[1]-1 : 1);
        sterm *T=terms+S.nt++;
        xtx_core_term_begin(T,S.p,count,f+g+num,xtx_alloc(1,xtx_core_term_store(f+g+num)));
        if (f) xtx_core_term_factor_map(T,0,1,codes[0],0,map[0],L[0],L[0]-1);
        if (g) xtx_core_term_factor_map(T,1,1,codes[1],0,map[1],L[1],L[1]-1);
        if (num) xtx_core_term_numeric(T,type>=MIX ? t : 2,x+(type>=MIX ? (t-2)*n : 0),1);
        xtx_core_term_end(T);
        S.p+=count;
    }
    assert(S.p==p);
    int stock=xtx_core_quad_sparse_rows(&S);
    assert(stock==(p>=128));
    double *V=xtx_alloc(p*p,sizeof(double)), *out[4];
    for (int i=0;i<p;i++) for (int j=0;j<=i;j++) V[i*p+j]=V[j*p+i]=draw();
    for (int r=0;r<4;r++) out[r]=xtx_alloc(n,sizeof(double));
    if (cancellation) {
        /* Row zero is (1, 1, ..., 1, 0). PSD V has one cancelling rank-one
           block on columns zero and one, plus one unit diagonal. */
        ((int *) codes[0])[0]=2;
        x[0]=1;
        memset(V,0,sizeof(double)*p*p);
        V[0]=V[p+1]=1e16;
        V[p]=V[1]=-1e16;
        V[(p-2)*(p+1)]=1;
        for (int k=0;k<2;k++) {
            S.n=n-k;
            xtx_jrows J;
            xtx_jrows_init(&J,xtx_rows_new(&S,XTX_ROWS_SEQUENTIAL,NAN),NULL,0,NULL,NULL,0);
            int ok=xtx_core_predict(&S,V,1e8,1,out[0],NULL,NULL);
            assert(ok);
            xtx_rows_predict(&J,NULL,S.n,V,1,out[1],NULL,NULL);
            printf("%d,%d,%.17g,%.17g,%.17g\n",(int)S.n,p,out[0][0],out[1][0],out[p*p>S.n][0]);
        }
        xtx_release(arena);
        return;
    }
    xtx_jrows J;
    xtx_jrows_init(&J,xtx_rows_new(&S,XTX_ROWS_SEQUENTIAL,NAN),NULL,0,NULL,NULL,0);
    int grid=L[0]*L[1], *ids=NULL,*first=NULL,m=n;
    if (categorical) {
        ids=xtx_alloc(n,sizeof(int));
        m=xtx_code_groups(1+two,codes,L,n,n,&ids,&first);
        assert(m>0 && m<=n);
    }
    /* Include cold and reused groups even when the live guard rejects them. */
    int routes=categorical?4:2;
    for (int T=1;T<=2;T++) {
        double times[4][6]={{0}}, worst=0;
        size_t scratch[4]={0};
        int reps=n<=4096 && p<=128 ? 6 : 1;
        for (int batch=-1;batch<6;batch++) for (int i=0;i<routes;i++) {
            int r=(batch&1) ? routes-i-1 : i;
            double start=ms();
            for (int rep=0;rep<reps;rep++) {
                void *base=xtx_mark();
                size_t held=peak=bytes[used];
                if (r==0) {
                    int ok=xtx_core_predict(&S,V,1e8,T,out[r],NULL,NULL);
                    assert(ok);
                } else {
                    int *id=ids, *row=first;
                    if (r==2) {
                        id=xtx_alloc(n,sizeof(int));
                        int distinct=xtx_code_groups(1+two,codes,L,n,n,&id,&row);
                        assert(distinct==m);
                    }
                    xtx_rows_predict(&J,r>=2?row:NULL,r>=2?m:n,V,T,out[r],NULL,NULL);
                    if (r>=2) for (int j=n;j-->0;) out[r][j]=out[r][id[j]-1];
                }
                scratch[r]=peak-held;
                xtx_release(base);
            }
            if (batch>=0) times[r][batch]=(ms()-start)/reps;
        }
        for (int r=1;r<routes;r++) for (int i=0;i<n;i++) {
            double d=fabs(out[0][i]-out[r][i]);
            assert(isfinite(d) && d<1e-10);
            if (r>1) assert(out[r][i]==out[1][i]);
            if (d>worst) worst=d;
        }
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4g",label[type],n,p,T,S.nt,stock,grid,m,categorical && grid<=n/2,reps,worst);
        for (int r=0;r<4;r++) {
            qsort(times[r],6,sizeof(double),cmp);
            if (r<routes) printf(",%.6f,%zu",(times[r][2]+times[r][3])/2,scratch[r]);
            else printf(",,");
        }
        puts(""); fflush(stdout);
    }
    xtx_release(arena);
}
int main(int argc, char **argv)
{
    openblas_set_num_threads(1);
    int sizes[]={4096,65536,400000}, widths[]={20,64,126,128,130,256,512};
    if (argc>1 && !strcmp(argv[1],"cancel")) {
        cancellation=1;
        puts("n,p,table,rows,candidate");
        experiment(MIX,400,20);
        return 0;
    }
    puts("type,n,p,workers,support,stock_rows,grid,distinct,bounded,reps,error,table_ms,table_bytes,plain_ms,plain_bytes,cold_ms,cold_bytes,reuse_ms,reuse_bytes");
    if (argc>1 && !strcmp(argv[1],"nine")) {
        int tall[]={4096,65536,400000}, wide[]={126,128,256,512,1024};
        for (int i=0;i<15;i++) {
            int j=(i*7)%15;
            experiment(NINE,tall[j%3],wide[j/3]);
        }
        return 0;
    }
    if (argc>1 && !strcmp(argv[1],"wide")) {
        int tall[]={100000,1000000}, wide[]={100,200,320,1024};
        for (int i=0;i<40;i++) {
            int j=(i*17)%40;
            experiment(j%TYPES,tall[j/TYPES%2],wide[j/TYPES/2]);
        }
        return 0;
    }
    for (int i=0;i<105;i++) {
        int j=(i*47)%105;
        experiment(j%TYPES,sizes[j/TYPES%3],widths[j/TYPES/3]);
    }
}

extern void dtrmm_(const char *,const char *,const char *,const char *,int *,int *,double *,const double *,int *,double *,int *);
void xtx_dtrmm(const char *s,const char *u,const char *t,const char *d,int m,int n,double a,const double *A,int lda,double *B,int ldb)
{
    dtrmm_(s,u,t,d,&m,&n,&a,A,&lda,B,&ldb);
}
