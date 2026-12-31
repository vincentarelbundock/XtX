/* Compare two C planners on already flattened graph records. See c.md. */
#define _POSIX_C_SOURCE 200809L
#include "xtx_core.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <assert.h>

typedef int *(*planner)(int, int, const int *, const int *, int, const xtx_value *, const xtx_value *, int, int *, int *);
extern int *original(int, int, const int *, const int *, int, const xtx_value *, const xtx_value *, int, int *, int *);
enum { MAX = 4096 };
static int graph[MAX*6], requested[MAX], stage[2][MAX], m, n, count;
static xtx_value metadata[MAX+4], results[MAX];

static int add(int op, int flag, int a, int b)
{
    graph[m++] = op;
    graph[m++] = flag;
    graph[m++] = 1 + (b != XTX_PLAN_NONE);
    graph[m++] = a;
    if (b != XTX_PLAN_NONE) graph[m++] = b;
    requested[n] = 1;
    return n++;
}

static const char *const labels[] = {"host","stages","copies","independent","weights","scores","solves","predict","selection","panel","pair","rows"};
static void build(int which, int len)
{
    m = n = 0;
    count = 4;
    metadata[0] = (xtx_value){XTX_VALUE_DESIGN, 2, 100000, 50, 0, 0};
    metadata[1] = (xtx_value){XTX_VALUE_DOUBLE, 1, 100000, 1, 0, 0};
    metadata[2] = (xtx_value){XTX_VALUE_DOUBLE, 1, 50, 1, 0, 0};
    metadata[3] = (xtx_value){XTX_VALUE_DOUBLE, 2, 50, 50, 0, 0};
    for (int i = 0; i < len; i++) {
        int prev = i ? i-1 : -2, d = -5-i;
        metadata[4+i] = metadata[0];
        switch (which) {
        case 0: case 1:
            add(XTX_OP_HOST, which, prev, XTX_PLAN_NONE); break;
        case 2:
            add(XTX_OP_GRAM, 1, -1, XTX_PLAN_NONE); break;
        case 3:
            add(XTX_OP_GRAM, 1, d, XTX_PLAN_NONE); count++; break;
        case 4:
            metadata[4+i] = metadata[1]; count++;
            add(XTX_OP_GRAM, 1, -1, d); break;
        case 5:
            metadata[4+i].type = XTX_VALUE_DENSE; count++;
            add(XTX_OP_CROSS, 1, d, -2); break;
        case 6:
            if (!i) add(XTX_OP_HOST, 0, -4, XTX_PLAN_NONE);
            else { metadata[4+i].rows = 50; metadata[4+i].type = XTX_VALUE_DOUBLE; count=i+5; add(XTX_OP_SOLVE, 0, 0, d); }
            break;
        case 7:
            metadata[4+i] = metadata[i%2 ? 3 : 2]; count++;
            add(i%2 ? XTX_OP_QUADRATIC : XTX_OP_PRODUCT, 0, -1, d); break;
        case 8:
            if (!(i%2)) {
                metadata[4+i].type = XTX_VALUE_DESIGN; count=i+5;
                add(XTX_OP_GRAM, 1, d, XTX_PLAN_NONE); requested[i] = 0;
            } else add(XTX_OP_SELECTION, 0, prev, XTX_PLAN_NONE);
            break;
        case 9: case 10:
            if (!(i%2)) {
                metadata[4+i].type = which == 9 ? XTX_VALUE_DENSE : XTX_VALUE_DESIGN; count = i+5;
                add(which == 9 ? XTX_OP_COLSUM : XTX_OP_GRAM, 1, d, XTX_PLAN_NONE);
            } else add(XTX_OP_CROSS, 1, d+1, -2);
            break;
        case 11:
            if (!(i%2)) { metadata[4+i] = metadata[1]; count=i+5; add(XTX_EXPR_NEG, 0, d, XTX_PLAN_NONE); requested[i] = 0; }
            else add(XTX_OP_CROSS, 1, -1, prev);
        }
    }
}

static double elapsed(planner f, int loops)
{
    struct timespec a,b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int k=0; k<loops; k++) {
        int size;
        int *p=f(n,m,graph,requested,count,metadata,results,0,stage[0],&size);
        assert(p);
        free(p);
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((b.tv_sec-a.tv_sec)*1e6 + (b.tv_nsec-a.tv_nsec)/1e3)/loops;
}

static int compare(const void *a,const void *b) { return (*(double*)a > *(double*)b) - (*(double*)a < *(double*)b); }

int main(int argc, char **argv)
{
    planner f[] = {original,xtx_plan};
    puts("case,nodes,edges,output_ints,baseline_us,candidate_us");
    for (int w = 0; w < (int)(sizeof labels/sizeof *labels); w++)
    for (int len=4; len <= (argc>1 ? atoi(argv[1]) : MAX); len*=4) {
        build(w,len);
        int size[2];
        int *p[2];
        for (int k=0;k<2;k++) p[k]=f[k](n,m,graph,requested,count,metadata,results,0,stage[k],&size[k]);
        assert(p[0] && p[1] && size[0]==size[1]);
        assert(!memcmp(p[0],p[1],size[0]*sizeof(int)));
        assert(!memcmp(stage[0],stage[1],n*sizeof(int)));
        free(p[0]); free(p[1]);
        double times[2][7];
        int reps[2];
        for (int k=0;k<2;k++) reps[k]=1+(int)(1800.0/(elapsed(f[k],1)+0.1));
        for (int r=0;r<7;r++) for (int t=0;t<2;t++) {
            int k=(r+t)%2;
            times[k][r]=elapsed(f[k],reps[k]);
        }
        for (int k=0;k<2;k++) qsort(times[k],7,sizeof(double),compare);
        printf("%s,%d,%d,%d,%.3f,%.3f\n",labels[w],n,m-3*n,size[0],times[0][3],times[1][3]);
        fflush(stdout);
    }
}
