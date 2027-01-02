#include "xtx_blocks.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
static double r(void) { return rand()/(double)RAND_MAX*2-1; }
enum { N = 20000, CELLS = 60 };
static double x[N], y[N], w[N], value[1024], low[1024];
static int index_[N];
static xtx_split split[1024];
/* The accumulation of add_product(), flush_set() and read_cell() for one
   worker and one set, against exact sums. */
int main(int argc, char **v)
{
    srand(atoi(v[1]));
    long bad = 0, cells = 0, sure = 0, infinite = 0;
    double worst = 0;
    for (int rep = 0; rep < 3000; rep++) {
        int n = 1+rand()%(rep%3 ? 2000 : N), K = rep%2 ? 17+rand()%(CELLS-17) : 1+rand()%16, kind = rep%8, form = 1+rand()%2+rand()%2;
        int wide = kind == 1 ? 300 : kind == 2 ? 40 : kind == 3 ? 10 : 0, alone = rand()%2, block = 1+rand()%1024;
        for (int i = 0; i < n; i++) {
            index_[i] = rand()%K;
            x[i] = kind == 4 ? rand()%9-4 : r(); y[i] = kind == 4 ? rand()%5-2 : r(); w[i] = kind == 4 ? rand()%3 : r();
            if (wide) { x[i] *= ldexp(1,rand()%wide-wide/2); y[i] *= ldexp(1,rand()%wide-wide/2); w[i] *= ldexp(1,rand()%wide-wide/2); }
            if (kind == 5) x[i] *= ldexp(1,i/100%60);                       /* growing terms */
        }
        if (kind >= 6) for (int i = n/2; i < n-n%2; i++) {                   /* near total cancellation */
            int j = i-n/2; x[i] = -x[j]; y[i] = y[j]; w[i] = w[j]; index_[i] = index_[j];
        }
        if (kind == 7) x[rand()%n] += 1e-9*r();
        int threes = form == 3, one = form == 1;
        xtx_len period = 8192;
        int e, depth; frexp((double)(period+block),&e); depth = e+1;
        xtx_split *total = calloc(2*CELLS,sizeof *total);
        double tail = 0, tails = 0, lost = 0, bound = 0, most = 0; int exponent = INT_MIN, since = 0, flushes = 0, dead = 0, pos = 0, neg = 0;
        for (int at = 0; at < n; at += block) {
            int m = n-at < block ? n-at : block;
            xtx_terms t = {.value=value,.low=low,.split=split};
            if (one) { t.value = x+at; t.low = NULL; t.extent = xtx_block_extent(x+at,m); }
            else if (threes) xtx_block_terms(&t,w+at,x+at,y+at,m);
            else xtx_block_terms(&t,w+at,x+at,NULL,m);
            frexp(t.extent.most,&e);
            if (t.extent.most > most) most = t.extent.most;
            pos |= t.extent.positive; neg |= t.extent.negative;
            if (!t.extent.finite || e+depth > DBL_MAX_EXP-4) { dead = 1; continue; }
#define FLUSH do { lost += xtx_flush_split(total,total+K,K); \
    bound += DBL_EPSILON*((since+2)*tail+2*(tails+tail+lost))+4*DBL_EPSILON*DBL_EPSILON*since*most; tails += tail; tail = 0; } while (0)
            if (t.extent.most > 0 && e+depth > exponent) {
                if (exponent != INT_MIN && since) { FLUSH; flushes++; }
                exponent = e+depth+1;
                if (exponent < DBL_MIN_EXP+2*DBL_MANT_DIG) exponent = DBL_MIN_EXP+2*DBL_MANT_DIG;
            }
            if (exponent == INT_MIN) continue;
            if (alone && K > 16) xtx_add_split(total+K,index_+at,&t,exponent,m);
            else { xtx_block_split(&t,exponent,m); xtx_scatter_split(total+K,K,index_+at,split,m); }
            tail += t.tail; since += m;
            if (since >= period) { FLUSH; since = 0; flushes++; }
        }
        if (since) { FLUSH; flushes++; }
        if (dead) { infinite++; free(total); continue; }
        double b = 0;
        if (tails+lost > 0) b = bound+2*DBL_EPSILON*(tails+lost);
        xtx_exact *s = calloc(K,sizeof *s);
        xtx_exact_block(s,index_,one ? NULL : w,x,threes ? y : NULL,n);
        for (int k = 0; k < K; k++) {
            double z = total[k].high+total[k].low, own = b;
            double relative = DBL_EPSILON*(double)(period+block+flushes+9)*fabs(z);
            if (b > 0 && !(pos && neg) && relative < own) own = relative;
            xtx_exact_add(s+k,-1,total[k].high,1); xtx_exact_add(s+k,-1,total[k].low,1);
            double err = fabs(xtx_exact_value(s+k));
            cells++; sure += own == 0;
            if (!(err <= own+(one ? 0 : n*DBL_MIN))) { if (bad++ < 6) printf("BAD rep %d kind %d form %d n %d K %d alone %d err %g bound %g z %g\n",rep,kind,form,n,K,alone,err,own,z); }
            if (own > 0 && err/own > worst) worst = err/own;
        }
        free(s); free(total);
    }
    printf("seed %s: %ld cells, %ld bad, %ld claimed exact, %ld out of range, largest error/bound %.3g\n",v[1],cells,bad,sure,infinite,worst);
    return bad != 0;
}
