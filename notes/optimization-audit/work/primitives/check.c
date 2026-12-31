/* Differential exercise for in-memory primitives. Compile against one source
   tree at a time. Include rows.c so the private selector can be checked. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include "rows.c"

void (*const xtx_check_interrupt)(void) = NULL;
void (*const xtx_blas_threads)(int) = NULL;
void xtx_error(const char *fmt, ...) { fprintf(stderr,"%s\n",fmt); abort(); }
static void *blocks[512];
static int nb;
static size_t bytes;
static int benchmark;
void *xtx_alloc(size_t n, size_t z) {
    bytes += n*z;
    if (nb == 512 || !(blocks[nb] = malloc(n*z + 1))) abort();
    if (!benchmark) memset(blocks[nb], 0x55, n*z);
    return blocks[nb++];
}
static void clear(void) { while (nb) free(blocks[--nb]); bytes=0; }
static unsigned seed = 541;
static unsigned rnd(int n) { seed=seed*1664525u+1013904223u; return (seed>>8)%n; }
#define OUT(x,n) fwrite((x),sizeof(*(x)),(n),stdout)
#define N 1048576
static int a[N], b[N], codes[N], jj[N], pp[N+1];
static double w[N], xx[N];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + 1e-9*t.tv_nsec; }
int main(int argc, char **argv) {
    xtx_key k[4], l[4];
    if (argc > 1) {
        benchmark=1;
        for (int i=0;i<N;i++) {a[i]=rnd(N/16); b[i]=i; w[i]=rnd(64);}
        for (int g=16;g<=N;g*=16) for(int j=1;j<=2;j++) for(int m=0;m<=1;m++) {
            k[0]=(xtx_key){.kind=XTX_KEY_INT,.x=a}; l[0]=(xtx_key){.kind=XTX_KEY_INT,.x=b};
            l[1]=k[1]=(xtx_key){.kind=XTX_KEY_DOUBLE,.x=w};
            for(int rep=0;rep<6;rep++) {
                double start=now();
                xtx_key_match(j,k,N,l,g,m?-1:0,codes);
                printf("%d %d %d %d %.6f %zu\n",g,j,m,rep,now()-start,bytes);
                clear();
            }
        }
        return 0;
    }
    for (int test=0;test<2000;test++) {
        int n=rnd(500), G=rnd(128), K=1+rnd(4), miss[]={0,1,-99,INT_MIN,22};
        int x[4][500]; double y[4][500];
        for (int j=0;j<K;j++) {
            for(int i=0;i<500;i++) {
                x[j][i]=rnd(20)?(int)rnd(7):INT_MIN;
                y[j][i]=rnd(20)?rnd(15)*0.5:NAN;
            }
            k[j]=(xtx_key){.kind=XTX_KEY_INT,.x=x[j],.na=1};
            l[j]=(xtx_key){.kind=XTX_KEY_DOUBLE,.x=y[j]};
            if(rnd(2)) l[j]=k[j];
            if(rnd(2)) k[j]=l[j];
        }
        int rc=xtx_key_match(K,k,n,l,G,miss[test%5],codes);
        OUT(&rc,1); OUT(codes,n);
        int nc=G?n:0;
        for (int i=0;i<nc;i++) a[i]=rnd(G);
        colsel sel=make_colsel(G,a,nc);
        OUT(sel.start,G+1); OUT(sel.pos,nc);
        sel=make_colsel(G,NULL,G);
        OUT(sel.start,G+1); OUT(sel.pos,G);
        clear();
    }
    for (int test=0;test<200;test++) {
        int n=test<4?300000:rnd(4096), ga=1+rnd(128), gb=1+rnd(32);
        const int *bk[]={b};
        for(int i=0;i<n;i++) {
            a[i]=1+(test%2?(int)rnd(ga):i*ga/n);
            b[i]=1+rnd(gb);
            w[i]=0.1*rnd(12);
        }
        xtx_crosstab *P=xtx_crosstab_begin(a,n,ga,1,bk,&gb,1+(test/2)%2);
        int size=xtx_crosstab_count(P,0,pp);
        OUT(pp,ga+1);
        for(int weighted=0;weighted<2;weighted++) {
            xtx_crosstab_fill(P,0,weighted?w:NULL,pp,jj,xx);
            OUT(jj,size); OUT(xx,size);
        }
        clear();
    }
    for (int mode=0;mode<3;mode++) for(int wide=0;wide<2;wide++) for(int workers=1;workers<=2;workers++) {
        int n=30000;
        for (int i=0;i<n;i++) w[i]=i%13==0 ? NAN : i%4-1;
        rterm terms[2]={{.ncomp=1,.count=1,.simple=1,.work=1,.comp={{.num=w,.nc=1}}},{.count=1,.off=1,.work=1}};
        rterm pair={.count=2,.work=1};
        xtx_rows d={.n=n,.p=2,.nterm=2,.term=terms,.scan_work=2,.na=NAN};
        xtx_rows other={.n=n,.p=2,.nterm=1,.term=&pair,.scan_work=1,.na=NAN};
        xtx_jrows J;
        xtx_jrows_init(&J,&d,NULL,n,mode==0?NULL:mode==1?&d:&other,NULL,n);
        int64_t cp[3], idx[60000];
        xtx_sparse *plan=xtx_rows_sparse_count(&J,workers,cp);
        xtx_rows_sparse_fill(plan,cp,wide,idx,xx);
        OUT(cp,3); fwrite(idx,wide?8:4,cp[2],stdout); OUT(xx,cp[2]);
        clear();
    }
    for (int t=0;t<100;t++) {
        xtx_len lens[]={1024,64,0};
        double *parts[]={w,w+1024,w+1088};
        xtx_sums s;
        xtx_sums_init(&s,10000000,1088,3,parts,lens);
        memset(w,0,sizeof(double)*1088);
        for(int i=0;i<t%8;i++) {
            for(int j=0;j<1088;j++) w[j]=j%5?(double)rnd(100)*.1:-0.;
            xtx_sums_add(&s,i%3?s.every:s.every/2);
        }
        xtx_sums_end(&s);
        OUT(w,1088);
        clear();
    }
    return 0;
}
