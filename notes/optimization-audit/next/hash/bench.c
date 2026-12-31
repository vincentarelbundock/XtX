#include "xtx_core.h"
#include <assert.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>
static void *ptrs[200];
static int live, policy, calls;
static size_t bytes, current, high;
void *xtx_alloc(size_t n, size_t s) { assert(live<200); bytes+=n*s; return ptrs[live++]=malloc(n*s); }
void *xtx_mark(void) { return NULL; }
void xtx_release(void *p) { (void)p; abort(); }
void xtx_error(const char *msg,...) { fprintf(stderr,"%s\n",msg); abort(); }
void (*const xtx_check_interrupt)(void)=NULL;
static void *tracked_calloc(size_t n,size_t s) {
    high = current+n*s > high ? current+n*s : high;
    current=n*s;
    calls++;
    return calloc(n,s);
}
static void tracked_free(void *p) { free(p); }
#include "groups-trial.c"
#include "chain.h"
#include "keys-trial.c"
static uint64_t seed=42;
static uint32_t draw(void){seed=seed*6364136223846793005ULL+1;return seed>>32;}
static double tick(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6;}
static int cmp(const void *a,const void *b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
static int distinct_arrays;
static void study(int n,int m,int span,int kind,int width,int shuffled,int cap){
    int *x=malloc(n*sizeof(int)), *out=malloc(n*sizeof(int)), *ref=malloc(n*sizeof(int));
    double *y=malloc((size_t)n*width*sizeof(double));
    const double *z[8];
    for(int j=0;j<width;j++)z[j]=distinct_arrays?y+(size_t)n*j:y;
    int row=kind<0, count=row?(distinct_arrays?6:4):2;
    for(int i=0;i<n;i++) x[i]=i%m;
    if(shuffled)for(int i=n-1;i>0;i--){ int j=draw()%(i+1),tmp=x[i];x[i]=x[j];x[j]=tmp; }
    for(int i=0;i<n;i++) {
        int group=x[i];
        x[i]=(int)((int64_t)(span-1)*group/(m-1))+1;
        y[i]=kind==XTX_KEY_DOUBLE?x[i]:group*0.25;
        if(distinct_arrays)for(int j=0;j<width-1;j++)
            y[i+(size_t)n*j]=sin(group*0.001+1./(j+1));
        ref[i]=group+1;
    }
    xtx_key k={kind,kind==XTX_KEY_DOUBLE?(const void*)y:x,0,span,NULL,NULL};
    const int *ic[]={x};
    rg_keys keys={1,width-1,ic,z};
    int first[6]={0}, stock=0;
    double ms[6][5]={{0}};
    size_t peak[6]={0};
    for(int r=-1;r<5;r++) {
        int order[6]={0,1,2,3,4,5};
        if(r>=0)for(int i=count-1;i>0;--i) {int j=draw()%(i+1);int q=order[i];order[i]=order[j];order[j]=q;}
        for(int j=0;j<count;j++) {
            policy=order[j];
            int reps=n<1000?300:n<20000?8:1;
            coding c={0};
            double begin=tick();
            for(int t=0;t<reps;t++){
                bytes=high=current=calls=0;
                if(row){
                    int q=policy==5 ? fixed(&keys,n,cap,out) : policy==4 ? chained(&keys,n,cap,out) : rg_hash_rows(&keys,n,cap,out);
                    assert(q==(m>cap?-1:m));
                    if(r<0 && q>0) {
                        if(!policy) memcpy(ref,out,n*sizeof(int));
                        else assert(!memcmp(ref,out,n*sizeof(int)));
                    }
                } else {
                    uint64_t lo=0,hi=0;
                    stock=choose(&k,n,&lo,&hi);
                    assert(hi-lo+1==span);
                    if(policy==0) code_table(&k,n,lo,span,out,&c);
                    else {int ok=code_hash(&k,n,out,&c);assert(ok);}
                    if(r<0) {
                        assert(c.G==m && !memcmp(ref,c.codes,n*sizeof(int)));
                        for(int g=0;g<m;g++){
                            assert(c.counts[g]==n/m+(g<n%m));
                            int val=(int)((int64_t)(span-1)*g/(m-1))+1;
                            if(kind==XTX_KEY_DOUBLE)assert(((double*)c.levels)[g]==val);
                            else assert(((int*)c.levels)[g]==val);
                        }
                    }
                }
                while(live) free(ptrs[--live]);
            }
            if(r>=0) ms[policy][r]=(tick()-begin)/reps;
            peak[policy]=bytes+high;
            first[policy]=calls;
        }
    }
    const char *names[]={"current","double","tiny","eager","chain","fixed"};
    for(int i=0;i<count;i++){
        qsort(ms[i],5,sizeof(double),cmp);
        printf("%s,%d,%d,%d,%d,%d,%d,%s,%d,%.6f,%zu,%d\n",
               row?"rows":kind==XTX_KEY_INT?"int":kind==XTX_KEY_CODES?"factor":"double",
               n,m,span,width,shuffled,cap,row?names[i]:i?"hash":"table",
               row?!i:i==stock,ms[i][2],peak[i],first[i]);
    }
    free(x); free(y); free(out); free(ref);
}
int main(int argc,char **argv){
    (void)argv;
    setvbuf(stdout,NULL,_IOLBF,0);
    puts("kernel,n,distinct,span,columns,shuffled,limit,policy,stock,median_ms,peak_bytes,allocs");
    if(argc>1) {
        distinct_arrays=1;
        int n=300000;
        int levels[]={2,8,9,32,63,64,65,4097,32769,70000,262145,n};
        for(int w=1;w<=8;w*=2)
            for(int i=0;i<12;i++) study(n,levels[i],levels[i],-1,w,1,n);
        study(n,n,n,-1,8,1,32769);
        study(n,n,n,-1,8,1,131072);
        return 0;
    }
    int sizes[]={512,8192,262144,1000000};
    for(int a=0;a<4;a++){
        int n=sizes[a];
        int u[]={2,64,65,512,513,4097,32769,262145,n/4,n};
        for(int w=1;w<=8;w*=8)for(int b=0;b<10;b++) {
            if(u[b]>n || (u[b]<500 && w>1 && n>500000) || (u[b]==n && b<9))continue;
            study(n,u[b],u[b],-1,w,1,n);
        }
        study(n,n,n,-1,1,0,n);
        study(n,n,n,-1,1,1,n/8);
        study(n,n,n,-1,8,1,n/2);
        if(n>500000)break;
        int spans[]={n/4,n,n+1,2*n,4*n-1,4*n,4*n+1,8*n,16*n};
        for(int b=0;b<9;b++){
            int span=spans[b];
            for(int j=0;j<3;j++){
                int kind=(int[]){XTX_KEY_INT,XTX_KEY_CODES,XTX_KEY_DOUBLE}[j];
                study(n,span<n?span:n,span,kind,1,1,n);
                study(n,32,span,kind,1,1,n);
            }
        }
    }
    for(int b=1;b<=8;b*=2) {
        study(1000000,32,b*1000000,XTX_KEY_INT,1,1,1000000);
        study(1000000,1000000,b*1000000,XTX_KEY_INT,1,1,1000000);
    }
}
