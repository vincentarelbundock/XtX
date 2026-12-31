/* The physical team changes; four fixed chunks and one serial merge do not.
   All operations fit in a single polling interval. */
#include "xtx_core.h"
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
xtx_len xtx_red_min_rows=8192;
static double x[262144];
static void grouped(int n, int workers, double out[8]) {
    double tmp[4][8]={{0}};
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
    for (int j=0;j<4;j++) {
        int start=xtx_chunk_start(n,4,j,1),end=xtx_chunk_start(n,4,j+1,1);
        for(int i=start;i<end;i++) tmp[j][i%8]+=x[i];
    }
    for(int i=0;i<8;i++) out[i]=((tmp[0][i]+tmp[1][i])+tmp[2][i])+tmp[3][i];
}
int main(void) {
    double ref[8],z[8];
    for(int i=0;i<262144;i++) x[i]=(i%13-6)/13.;
    puts("n,trial,policy,workers,repeats,us,cpu_us");
    for(int n=128;n<=262144;n*=2) {
        grouped(n,1,ref);
        for(int r=0;r<6;r++) for(int j=0;j<2;j++) {
            int policy=(r+j)%2;
            xtx_red_min_rows=policy?1:8192;
            int t=xtx_reduce_threads(4,n,n,8);
            int k=1+400000/n;
            grouped(n,t,z);
            clock_t c=clock();
            double start=omp_get_wtime();
            for(int b=0;b<k;b++) {
                grouped(n,t,z);
                if(memcmp(z,ref,sizeof(z)))abort();
            }
            double wall=(omp_get_wtime()-start)*1e6/k;
            double cpu=(double)(clock()-c)/CLOCKS_PER_SEC*1e6/k;
            printf("%d,%d,%d,%d,%d,%.4f,%.4f\n",n,r,policy,t,k,wall,cpu);
        }
    }
}
