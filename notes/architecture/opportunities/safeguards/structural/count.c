/* Compare the mapped arithmetic in reduce.c using predecoded inputs. */
#include <stdio.h>
#include <omp.h>
#include <assert.h>
#include "c/src/reduce.c"
#include "counted.h"

enum { N=200000, P=100, Q=30, G=8, R=15, B=2048 };
static int ia[N],ib[N],group[N];
static double w[N];
static xtx_dot sum[2][P*Q*G];
static int compare(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a>b)-(a<b);
}
static void run(const char *name, int a, int b, int grouped, int weighted, int omitted)
{
    encoding left = {.axis=&ia,.width=P}, right = {.axis=&ib,.width=Q};
    row_column ca={.levels=a ? &left : NULL}, cb={.levels=b ? &right : NULL};
    row_panel x={.active=1,.columns=&ca,.intercept=-1};
    row_panel y={.active=1,.columns=&cb,.intercept=-1};
    xtx_partition by=xtx_group_membership(grouped ? group : NULL,N,grouped ? G : 1,grouped);
    int stride=(a?P:1)*(b?Q:1), cells=stride*by.domain;
    double ms[2][R];
    for (int r=-1;r<R;r++) {
        for (int p=0;p<2;p++) {
            int k=p^((r+1)%2);
            void (*fn)(const row_panel*,const row_panel*,const double*,xtx_dot*,xtx_len,
                       int,const xtx_len*,xtx_partition,xtx_len,int)= k ? counted : column_product;
            memset(sum[k],0,cells*sizeof(xtx_dot));
            double start=omp_get_wtime();
            for (int at=0;at<N;at+=B) {
                ca.index=a ? ia+at : NULL;
                cb.index=b ? ib+at : NULL;
                fn(&x,&y,weighted ? w+at : NULL,sum[k],at,N-at<B ? N-at : B,NULL,by,stride,0);
            }
            if (r>=0) ms[k][r]=(omp_get_wtime()-start)*1e6;
        }
        assert(!memcmp(sum[0],sum[1],cells*sizeof(xtx_dot)));
    }
    if (!weighted) {
        long total=0;
        for (int i=0;i<cells;i++) total+=(long)sum[1][i].sum;
        assert(total==N-omitted);
    }
    for (int k=0;k<2;k++) qsort(ms[k],R,sizeof(double),compare);
    printf("%s\t%.2f\t%.2f\t%.2f\n",name,ms[0][R/2],ms[1][R/2],ms[0][R/2]/ms[1][R/2]);
}
int main(void)
{
    unsigned s=123;
    int dropped=0, skipped=0;
    for (int i=0;i<N;i++) {
        s=1664525u*s+1013904223u;
        ia[i]=(s>>16)%P;
        ib[i]=(s>>8)%Q;
        group[i]=i%17 ? 1+(s%G) : 0;
        w[i]=s/4000000001.;
        if (!group[i]) dropped++;
    }
    puts("fixture\tchecked_us\tcounted_us\tspeedup");
    run("intercept",0,0,0,0,0);
    run("factor",1,0,0,0,0);
    run("cross",1,1,0,0,0);
    run("group",1,0,1,0,dropped);
    run("weighted",1,0,0,1,0);
    run("weighted-cross",1,1,0,1,0);
    for (int i=0;i<N;i++) if (!ia[i]) { ia[i]=-1; skipped++; }
    run("omitted",1,0,0,0,skipped);
    xtx_dot t={.sum=0x1p53};
    count_cell(&t,0,NULL,NULL,NULL,0,xtx_group_membership(NULL,INT64_C(9007199254740993),1,0),0,1);
    assert(t.error==1.);
}
