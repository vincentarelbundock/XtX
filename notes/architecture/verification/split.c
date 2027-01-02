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
/* The accumulation of add_sets(), bound_sets(), join_sets() and
   read_split() for two workers and one set, against exact sums. */
int main(int argc, char **v)
{
    srand(atoi(v[1]));
    long bad = 0, cells = 0, sure = 0, infinite = 0;
    double worst = 0;
    for (int rep = 0; rep < 3000; rep++) {
        int n = 1+rand()%(rep%3 ? 2000 : N), K = rep%2 ? 17+rand()%(CELLS-17) : 1+rand()%16, kind = rep%8, form = 1+rand()%2+rand()%2;
        int wide = kind == 1 ? 300 : kind == 2 ? 40 : kind == 3 ? 10 : 0, sorted = rand()%2, block = 1+rand()%1024;
        for (int i = 0; i < n; i++) {
            index_[i] = sorted ? (int)((long)i*K/n) : rand()%K;
            x[i] = kind == 4 ? rand()%9-4 : r(); y[i] = kind == 4 ? rand()%5-2 : r(); w[i] = kind == 4 ? rand()%3 : r();
            if (wide) { x[i] *= ldexp(1,rand()%wide-wide/2); y[i] *= ldexp(1,rand()%wide-wide/2); w[i] *= ldexp(1,rand()%wide-wide/2); }
            if (kind == 5) x[i] *= ldexp(1,i/100%60);                       /* growing terms */
        }
        if (kind >= 6) for (int i = n/2; i < n-n%2; i++) {                   /* near total cancellation */
            int j = i-n/2; x[i] = -x[j]; y[i] = y[j]; w[i] = w[j]; index_[i] = index_[j];
        }
        if (kind == 7) x[rand()%n] += 1e-9*r();
        int threes = form == 3, one = form == 1;
        int e, depth; frexp((double)n,&e); depth = e+1;
        xtx_split *total = calloc(2*CELLS,sizeof *total);
        int cutoff = rand()%2 ? n : rand()%(n+1), dead = 0, pos = 0, neg = 0, moves = 0, rows = 0, last[2];
        double tail = 0, moved = 0, bound = 0;
        for (int part = 0; part < 2; part++) {
            xtx_split *own = total+part*K;
            double low_parts = 0, shifted = 0, most = 0; int exponent = INT_MIN, changes = 0, from = part ? cutoff : 0, to = part ? n : cutoff;
            xtx_empty_split(own,K);
            for (int at = from; at < to; at += block) {
                int m = to-at < block ? to-at : block;
                xtx_terms t = {.value=value,.low=low,.split=split};
                if (one) { t.value = x+at; t.low = NULL; t.extent = xtx_block_extent(x+at,m); }
                else if (threes) xtx_block_terms(&t,w+at,x+at,y+at,m);
                else xtx_block_terms(&t,w+at,x+at,NULL,m);
                frexp(t.extent.most,&e);
                if (t.extent.most > most) most = t.extent.most;
                pos |= t.extent.positive; neg |= t.extent.negative;
                if (!t.extent.finite || e+depth > DBL_MAX_EXP-4) { dead = 1; continue; }
                int least = DBL_MIN_EXP+2*DBL_MANT_DIG, next = t.extent.most > 0 && e+depth+1 > least ? e+depth+1 : least;
                if (next-1 > exponent) {
                    if (exponent != INT_MIN) { changes++; shifted += xtx_regrid_split(own,K,next); }
                    exponent = next;
                }
                xtx_block_split(&t,exponent,m);
                xtx_scatter_split(own,index_+at,split,m);
                low_parts += t.tail;
            }
            bound += DBL_EPSILON*(to-from+changes+2)*(low_parts+shifted)+4*DBL_EPSILON*DBL_EPSILON*(to-from)*most;
            tail += low_parts; moved += shifted; last[part] = exponent;
            if (changes > moves) moves = changes;
            if (to-from > rows) rows = to-from;
        }
        int common = last[0] > last[1] ? last[0] : last[1];
        for (int part = 0; part < 2; part++) if (last[part] != INT_MIN && last[part] != common) {
            moved += xtx_regrid_split(total+part*K,K,common);
            moves++;
        }
        xtx_join_split(total,total+K,K);
        if (dead) { infinite++; free(total); continue; }
        double b = 0;
        if (tail+moved > 0) b = bound+4*DBL_EPSILON*(tail+moved);
        int *met = calloc(K,sizeof *met);
        for (int i = 0; i < n; i++) met[index_[i]] = 1;
        xtx_exact *s = calloc(K,sizeof *s);
        xtx_exact_block(s,index_,one ? NULL : w,x,threes ? y : NULL,n);
        for (int k = 0; k < K; k++) {
            double z = total[k].high+total[k].low, own = b;
            double relative = DBL_EPSILON*(double)(rows+moves+10)*(moves+1)*fabs(z);
            if (b > 0 && !(pos && neg) && relative < own) own = relative;
            if (xtx_blank_cell(total[k].high,total[k].low)) {
                if (met[k]) bad++;
                own = 0;
            } else if (!met[k]) bad++;
            xtx_exact_add(s+k,-1,total[k].high,1); xtx_exact_add(s+k,-1,total[k].low,1);
            double err = fabs(xtx_exact_value(s+k));
            cells++; sure += own == 0;
            if (!(err <= own+(one ? 0 : n*DBL_MIN))) { if (bad++ < 6) printf("BAD rep %d kind %d form %d n %d K %d sorted %d err %g bound %g z %g\n",rep,kind,form,n,K,sorted,err,own,z); }
            if (own > 0 && err/own > worst) worst = err/own;
        }
        free(s); free(total); free(met);
    }
    printf("seed %s: %ld cells, %ld bad, %ld claimed exact, %ld out of range, largest error/bound %.3g\n",v[1],cells,bad,sure,infinite,worst);
    return bad != 0;
}
