/* Compare grouped-sum worker assignments on the same inputs. */
#include "xtx_core.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <string.h>

static void poll(void) {}
void (*const xtx_check_interrupt)(void) = poll;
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

int observed[2];
extern __typeof__(xtx_group_sum) xtx_group_sum0,xtx_group_sum1,xtx_group_sum2,xtx_group_sum3,xtx_group_sum4;
static __typeof__(xtx_group_sum) *run[] = {xtx_group_sum0,xtx_group_sum1,xtx_group_sum2,xtx_group_sum3,xtx_group_sum4};
static const char *names[]={"base","rows","axis","grid","ordered"};
static int compare(const void *p,const void *q) {
    double x=*(const double*)p,y=*(const double*)q;
    return (x>y)-(x<y);
}
static uint64_t state;
static unsigned draw(void) {
    state=state*UINT64_C(6364136223846793005)+1;
    return (unsigned)(state>>32);
}

static int np;
static void measure(int n,int k,int G,int row,int nt,int layout,int reps) {
    int *codes=malloc(sizeof(int)*n);
    double *x=malloc((size_t)n*k*sizeof(double)), *y=malloc((size_t)k*G*sizeof(double)), *ref=calloc((size_t)k*G,sizeof(double));
    state=916;
    for(int i=0;i<n;i++) {
        int j=draw()%G;
        if(layout==1) j=(int)((long long)i*G/n);
        if(layout==2 && draw()%10) j=0;
        codes[i]=j+1;
        for(int a=0;a<k;a++) {
            double v=(int)(draw()%65536)-32768;
            x[row?i*k+a:i+n*a]=v;
            ref[j+G*a]+=v;
        }
    }
    double times[5][15]; int r[5],c[5]; size_t bytes[5];
    for(int s=-1;s<reps;s++) {
        int z=draw()%np;
        for(int f=0;f<np;f++) {
            int a=(f+z)%np;
            memset(y,0x55,sizeof(double)*k*G);
            void *mark=xtx_mark();peak=0;
            double t=omp_get_wtime();
            run[a](codes,n,G,k,x,row,nt,y);
            double ms=(omp_get_wtime()-t)*1e3;
            r[a]=observed[0];c[a]=observed[1];bytes[a]=peak;
            xtx_release(mark);
            if(s>=0) times[a][s]=ms;
            assert(!memcmp(ref,y,sizeof(double)*k*G));
        }
    }
    for(int i=0;i<np;i++){
        qsort(times[i],reps,sizeof(double),compare);
        printf("%d,%d,%d,%d,%d,%d,%s,%d,%d,%zu,%.6f\n",n,k,G,row,nt,layout,names[i],r[i],c[i],bytes[i],times[i][reps/2]);
    }
    fflush(stdout);free(codes);free(x);free(y);free(ref);
}
static void accuracy(void) {
    puts("n,k,G,row_major,pattern,policy,row_parts,col_parts,diff_vs_base,max_abs_error");
    for(int n=40003; n<2000000; n=n==40003 ? 1000003 : 3000000)
    for(int k=2;k<=3;k++)
    for(int G=1;G<=17;G+=16)
    for(int row=0;row<=1;row++)
    for(int pat=0;pat<3;pat++) {
        int *codes=malloc(n*sizeof(int));
        double *x=malloc((size_t)n*k*sizeof(double)), y[64],ref[64];
        __float128 truth[64]={0};
        state=12;
        for(int i=0;i<n;i++) {
            int g=draw()%G; codes[i]=1+g;
            for(int j=0;j<k;j++) {
                double v=((int)(draw()%2000001)-1000000)*1e-6;
                if(pat==1) v=0.1;
                if(pat==2) v=i==0 ? 0x1p54 : i==n-1 ? -0x1p54 : 1.;
                truth[g+G*j]+=v;
                x[row?i*k+j:j*n+i]=v;
            }
        }
        for(int a=0;a<5;a++) {
            void *mark=xtx_mark();
            run[a](codes,n,G,k,x,row,4,y);
            if(!a) memcpy(ref,y,sizeof(double)*G*k);
            int diff=0;
            double err=0;
            for(int j=0;j<G*k;j++){
                if(memcmp(ref+j,y+j,sizeof(double))) diff++;
                double d=fabs((double)(truth[j]-y[j]));
                if(d>err) err=d;
            }
            printf("%d,%d,%d,%d,%d,%s,%d,%d,%d,%.10g\n",n,k,G,row,pat,names[a],observed[0],observed[1],diff,err);
            assert(a!=4 || !diff);
            xtx_release(mark);
        }
        free(x);free(codes);
    }
}
int main(int argc,char **argv){
    if (argc>1 && !strcmp(argv[1],"alignment")) {
        int n=1000003,G=4;
        int *c=malloc(n*sizeof(int));
        double *x=malloc(2*n*sizeof(double)), *buf=aligned_alloc(64,128);
        for(int i=0;i<n;i++){c[i]=1+draw()%G;x[i]=x[i+n]=1;}
        puts("offset_bytes,policy,median_ms");
        for(int off=0;off<8;off+=4) {
            double *y=buf+off;
            double times[5][11];
            for(int r=0;r<11;r++) for(int j=0;j<5;j++) {
                int a=(r+j)%5;
                void *mark=xtx_mark();
                double start=omp_get_wtime();
                run[a](c,n,G,2,x,0,4,y);
                times[a][r]=1000*(omp_get_wtime()-start);
                assert(y[0]+y[1]+y[2]+y[3]==n && !memcmp(y,y+G,sizeof(double)*G));
                xtx_release(mark);
            }
            for(int a=0;a<5;a++) {
                qsort(times[a],11,sizeof(double),compare);
                printf("%d,%s,%.6f\n",off*8,names[a],times[a][5]);
            }
        }
        free(buf);free(x);free(c);
        return 0;
    }
    if (argc>1 && !strcmp(argv[1],"fixture")) {
        int n=40003,G=17;
        int *c=malloc(n*sizeof(int));
        double *x=malloc(2*n*sizeof(double)), y[34], serial[34];
        assert(fread(c,sizeof(int),n,stdin)==n);
        puts("row_major,policy,different_doubles");
        for(int row=0;row<=1;row++) {
            assert(fread(x,sizeof(double),2*n,stdin)==2*n);
            if (!row) for(int j=0;j<2;j++) run[0](c,n,G,1,x+n*j,0,1,serial+j*G);
            for(int a=0;a<5;a++) {
                void *mark=xtx_mark();
                run[a](c,n,G,2,x,row,4,y);
                int diff=0;
                for(int i=0;i<34;i++) diff+=memcmp(y+i,serial+i,sizeof(double))!=0;
                printf("%d,%s,%d\n",row,names[a],diff);
                xtx_release(mark);
            }
        }
        free(c); free(x);
        return 0;
    }
    if (argc>1 && !strcmp(argv[1],"accuracy")) { accuracy();return 0; }
    np=argc>3 ? 5 : 4;
    int reps=argc>1?atoi(argv[1]):5;
    assert(reps<=15 && reps>=1);
    puts("n,k,G,row_major,request,layout,policy,row_parts,col_parts,bytes,ms");
    if (argc > 4) {
        int levels[]={2,3,4,8,17,4096,16384};
        int sizes[]={40003,1000003,4000001};
        for(int i=0;i<7;i++) for(int j=0;j<3;j++) {
            measure(sizes[j],2,levels[i],0,4,0,reps);
            measure(sizes[j],2,levels[i],1,4,0,reps);
        }
        return 0;
    }
    if (argc > 3) {
        int levels[]={1,17,64,256,1024,4096,8192};
        for(int row=0;row<=1;row++) for(int i=0;i<7;i++) {
            measure(1000003,2,levels[i],row,4,0,reps);
            measure(4000001,2,levels[i],row,4,0,reps);
        }
        return 0;
    }
    if (argc > 2) {
        int levels[]={1,256,4096,16384,32768,65536,98304,196608,248000,360000,490000};
        for (int k=2;k<=3;k++) for(int row=0;row<=1;row++) for(int i=0;i<11;i++)
            measure(1000003,k,levels[i],row,4,0,reps);
        for (int k=2;k<=3;k++) for(int row=0;row<=1;row++) for(int i=0;i<6;i++)
            measure(132511,k,levels[i],row,4,0,reps);
        return 0;
    }
    int width[]={1,2,3,4,8}, groups[]={64,8192,131072};
    for(int t=1;t<=4;t*=2)
        for(int i=0;i<5;i++) for(int row=0;row<=1;row++)
            for(int j=0;j<3;j++) measure(1000003,width[i],groups[j],row,t,0,reps);
    for(int l=1;l<=2;l++) for(int i=1;i<=2;i++) for(int row=0;row<=1;row++)
        for(int j=0;j<3;j+=2) measure(1000003,width[i],groups[j],row,4,l,reps);
    for(int i=1;i<=2;i++) for(int row=0;row<=1;row++) {
        measure(4099,width[i],64,row,4,0,reps);
        measure(32771,width[i],64,row,4,0,reps);
        measure(4000001,width[i],64,row,4,0,reps);
    }
}
