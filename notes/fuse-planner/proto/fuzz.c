#include <stdio.h>
#include <stdlib.h>
#include "plan.h"
static int r(int k) { return rand() % k; }
int main(void)
{
    static const int kinds[] = {0, 3, 4, 5, 6, 7, 8, 9, 13, 17, 32, 33, 33, 34, 34, 34, 35, 35, 36, 36, 2, 99};
    long plans = 0, bad = 0;
    for (int it = 0; it < 400000; it++) {
        srand(it);
        int n = 1 + r(it % 50 == 0 ? 300 : 14), nx = 1 + r(6), m = 0, *g = malloc(n * 6 * sizeof(int)), *stage = malloc(n * sizeof(int)), *by = malloc(n * sizeof(int));
        xtx_value *o = malloc(nx * sizeof *o), *d = calloc(n, sizeof *d);
        xtx_tile_plan *p = malloc((n + 1) * sizeof *p);
        nx += 3; o = realloc(o, nx * sizeof *o);
        for (int i = 0; i < nx; i++) o[i] = i == 1 ? (xtx_value) {2, 1, 4, 1} : i == 2 || i == 3 ? (xtx_value) {2, 1 + (r(9) == 0), 50, 1} : i == 0 ? (xtx_value) {1, 2, 50, 4} : (xtx_value) {r(5), r(3), r(4) ? 50 : 4, r(4) ? 1 : 4};
        for (int i = 0; i < n; i++) {
            int k = i == 0 && r(4) ? 33 : kinds[r(22)], a = r(12) == 0 ? r(4) : (k >= 33 && k <= 34) || (k >= 3 && k <= 7) || k == 17 ? 2 : k == 35 ? 1 + r(2) : 1, f = (r(12) != 0) * (k >= 34) + 2 * (r(k >= 34 ? 2 : 30) == 0) + 4 * (r(40) == 0);
            if (f & 4) d[i] = (xtx_value) {r(5), r(3), 50, 1};
            g[m++] = k; g[m++] = f; g[m++] = a;
            for (int j = 0; j < a; j++) g[m++] = i == 0 || r(3) == 0 || (j == 0 && k >= 33 && k < 36) ? -1 - (j == 0 && k >= 33 && k < 36 ? 0 : k == 33 && r(6) ? 1 : 2 + r(nx - 2)) : r(i);
        }
        if (r(500) == 0) g[r(m)] = r(400) - 200; /* (malformed) */
        int k = xtx_plan(n, m, g, nx, o, d, stage, by, p);
        if (k < 0) bad++; else plans += k;
        for (int i = 0; i < k; i++) if (p[i].cross < 0 || p[i].nodes < 1 || p[i].g >= p[i].nodes || p[i].h >= p[i].nodes || p[i].total >= p[i].nodes) { printf("wrong plan %d\n", it); return 1; }
        free(g); free(stage); free(by); free(o); free(d); free(p);
    }
    printf("%ld plans, %ld malformed graphs refused\n", plans, bad);
    return 0;
}
