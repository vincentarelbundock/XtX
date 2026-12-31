/* Experimental evaluator for factor-scopes.py. Complete rows, int dimensions.
   Intern tuples without forming a mixed-radix index or multiplying level counts. */
#include <stdint.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

int intern(int n, int k, const int **keys, int *ids, int *unique) {
    size_t size = 1;
    while (size < 2*(size_t)n) size *= 2;
    int *slots = calloc(size, sizeof(int));
    if (!slots) return -1;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t hash = 0;
        for (int j = 0; j < k; ++j) hash = hash*1000003 + keys[j][i];
        size_t h = (hash * UINT64_C(11400714819323198485) >> 16) & (size-1);
        while (slots[h]) {
            int u = unique[slots[h]-1], j = 0;
            while (j < k && keys[j][i] == keys[j][u]) ++j;
            if (j == k) break;
            h = (h+1) & (size-1);
        }
        if (!slots[h]) {
            unique[count++] = i;
            slots[h] = count;
        }
        ids[i] = slots[h]-1;
    }
    free(slots);
    return count;
}

/* Each source contributes a vector indexed by a categorical code and
   scaled by a numeric product. Sum first, then take a squared norm. */
void evaluate(int n, int p, int k, const int **ids, const double **tables,
              const double **weights, double *out, int threads, double *work) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        double *v = work + (size_t)omp_get_thread_num()*p;
        memset(v,0,p*sizeof(double));
        for (int j = 0; j < k; ++j) {
            int g = ids[j] ? ids[j][i] : 0;
            const double *b = tables[j] + (size_t)g*p;
            double x = weights[j] ? weights[j][i] : 1;
            for (int h = 0; h < p; ++h) v[h] += x*b[h];
        }
        double sum = 0;
        for (int h = 0; h < p; ++h) sum += v[h]*v[h];
        out[i] = sum;
    }
}
