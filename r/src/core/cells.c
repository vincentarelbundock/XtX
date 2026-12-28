/* Weighted basis moments of the observed combinations of factor levels,
   and of pairs of levels: the state of a compact Gram operator. Each cell
   is an observed tuple of codes; within it a row is a numeric basis of q
   columns (the first is 1) times a sparse map from basis coordinates to
   coefficients. The host derives the maps from the terms of the design. */
#include "xtx_core.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void interrupt(xtx_len i)
{
    if (!(i & 65535) && xtx_check_interrupt) xtx_check_interrupt();
}

xtx_len xtx_core_cell_map(int k, const int *const *codes, const int *levels, int n,
                          int cap, int *map, int **first)
{
    if (k < 1 || cap < 1 || cap >= n) xtx_error("invalid number of cells");
    int size = 1, *stride = (int *) xtx_alloc(k, sizeof(int));
    for (int j = 0; j < k; j++) {
        if (levels[j] < 1) xtx_error("missing factor levels");
        stride[j] = size;
        size = size > cap / levels[j] ? 0 : size * levels[j];
    }
    /* When the Cartesian product fits the search range, level codes
       provide a collision-free index. Allocate ids only for seen cells. */
    if (!size) return xtx_group_rows(k, codes, 0, NULL, n, (double) cap / n, map, first);
    int m = 0, *slot = (int *) xtx_alloc(size, sizeof(int)), *rows = (int *) xtx_alloc(size, sizeof(int));
    memset(slot, 0, size * sizeof(int));
    for (int i = 0; i < n; i++) {
        interrupt(i);
        int key = 0;
        for (int j = 0; j < k; j++) {
            int code = codes[j][i];
            if (code < 1 || code > levels[j]) xtx_error("invalid factor code");
            key += (code - 1) * stride[j];
        }
        if (!slot[key]) {
            rows[m++] = i + 1;
            slot[key] = m;
        }
        map[i] = slot[key];
    }
    *first = rows;
    return m;
}

static void check_layout(const xtx_cells *c)
{
    if (c->q < 1 || c->q > 46340 || c->k < 1 || c->m < 1 || c->p < 1) xtx_error("invalid cell dimensions");
    for (int j = 0; j < c->k; j++)
        if (c->tag[j] < 1 || c->tag[j] > c->q) xtx_error("invalid basis coordinate");
    for (xtx_len j = 0; j < (xtx_len) c->k * c->m; j++)
        if (c->index[j] < 0 || c->index[j] > c->p) xtx_error("invalid coefficient");
}

void xtx_core_cell_moments(const xtx_cells *c, int n, const int *map, const double *const *basis,
                           const double *w, int nrhs, const double *rhs,
                           double *mom, double *diag, double *prod)
{
    check_layout(c);
    int q = c->q, k = c->k, m = c->m, p = c->p;
    const int *b = c->tag, *ix = c->index;
    double *score = NULL;
    /* Wide response batches on additive designs may have many more cell
       coordinates than coefficients. Bound scratch by the larger of the
       moment table and the output, otherwise scatter directly. */
    if (nrhs && (nrhs <= q || (xtx_len) m * q <= p))
        score = (double *) xtx_alloc((size_t) m * q * nrhs, sizeof(double));
    xtx_zero(mom, (xtx_len) m * q * q);
    xtx_zero(diag, p);
    if (nrhs) xtx_zero(prod, (xtx_len) p * nrhs);
    if (score) xtx_zero(score, (xtx_len) m * q * nrhs);
    double *v = (double *) xtx_alloc(q, sizeof(double));
    v[0] = 1;
    for (int i = 0; i < n; i++) {
        interrupt(i);
        if (map[i] < 1 || map[i] > m) xtx_error("invalid cell id");
        xtx_len a = (xtx_len) (map[i] - 1) * q;
        double wi = w ? w[i] : 1;
        for (int j = 1; j < q; j++) v[j] = basis[j][i];
        for (int j = 0; j < q; j++) {
            double *u = mom + (a + j) * q, t = wi * v[j];
            for (int h = 0; h <= j; h++) u[h] += t * v[h];
        }
        for (int h = 0; h < nrhs; h++) {
            double y = rhs[i + (xtx_len) n * h];
            if (score) {
                double *dest = score + a * nrhs + (xtx_len) h * q;
                for (int j = 0; j < q; j++) dest[j] += y * v[j];
            } else {
                const int *cols = ix + (xtx_len) (map[i] - 1) * k;
                double *dest = prod + (xtx_len) h * p;
                for (int j = 0; j < k; j++)
                    if (cols[j]) dest[cols[j] - 1] += y * v[b[j] - 1];
            }
        }
    }
    for (xtx_len a = 0; a < m; a++) {
        double *u = mom + a * q * q;
        for (int j = 0; j < q; j++)
            for (int h = 0; h < j; h++) u[j + h * q] = u[h + j * q];
        for (int j = 0; j < k; j++) {
            int col = ix[a * k + j], h = b[j] - 1;
            if (!col) continue;
            diag[col - 1] += u[h * (q + 1)];
            if (score) for (int l = 0; l < nrhs; l++)
                prod[col - 1 + (xtx_len) p * l] += score[(a * nrhs + l) * q + h];
        }
    }
}

/* Apply T' blockdiag(M) T in coefficient order. */
void xtx_core_cell_mult(const xtx_cells *c, const double *mom, const double *ridge,
                        int nrhs, const double *x, double *z)
{
    check_layout(c);
    int q = c->q, k = c->k, p = c->p;
    const int *b = c->tag, *ix = c->index;
    double *a = (double *) xtx_alloc(q, sizeof(double)), *y = (double *) xtx_alloc(q, sizeof(double));
    for (int h = 0; h < nrhs; h++)
        for (int j = 0; j < p; j++)
            z[(xtx_len) h * p + j] = ridge[j] * x[(xtx_len) h * p + j];
    for (int i = 0; i < c->m; i++, ix += k, mom += (xtx_len) q * q) {
        interrupt(i);
        for (int l = 0; l < nrhs; l++) {
            const double *from = x + (xtx_len) l * p;
            double *to = z + (xtx_len) l * p;
            xtx_zero(a, q);
            xtx_zero(y, q);
            for (int j = 0; j < k; j++)
                if (ix[j]) a[b[j] - 1] += from[ix[j] - 1];
            for (int j = 0; j < q; j++)
                for (int h = 0; h < q; h++) y[h] += mom[h + (xtx_len) q * j] * a[j];
            for (int j = 0; j < k; j++)
                if (ix[j]) to[ix[j] - 1] += y[b[j] - 1];
        }
    }
}

/* The blocks hold a few basis columns each: no blocking, no BLAS call. */
int xtx_core_cell_factor(int m, int q, double *a)
{
    double *scale = (double *) xtx_alloc(q, sizeof(double));
    for (int i = 0; i < m; i++, a += (xtx_len) q * q) {
        interrupt(i);
        for (int j = 0; j < q; j++) scale[j] = a[j * (xtx_len) (q + 1)];
        for (int j = 0; j < q; j++) {
            double *col = a + (xtx_len) j * q, d = col[j];
            for (int h = 0; h < j; h++) d -= a[j + (xtx_len) h * q] * a[j + (xtx_len) h * q];
            /* (false for NaN) */
            if (!(d > 0) || !isfinite(d) || d <= sqrt(DBL_EPSILON) * scale[j]) return 0;
            d = sqrt(d);
            col[j] = d;
            for (int h = 0; h < j; h++) {
                const double *prev = a + (xtx_len) h * q;
                double u = prev[j];
                for (int r = j + 1; r < q; r++) col[r] -= prev[r] * u;
            }
            for (int r = j + 1; r < q; r++) col[r] /= d;
        }
    }
    return 1;
}

void xtx_core_cell_solve(int m, int q, const double *a, int nrhs, double *x)
{
    xtx_len ld = (xtx_len) m * q;
    for (int i = 0; i < m; i++, a += (xtx_len) q * q) {
        interrupt(i);
        for (int l = 0; l < nrhs; l++) {
            double *z = x + (xtx_len) i * q + ld * l;
            for (int j = 0; j < q; j++) {
                z[j] /= a[j + (xtx_len) j * q];
                for (int r = j + 1; r < q; r++) z[r] -= a[r + (xtx_len) j * q] * z[j];
            }
            for (int j = q - 1; j >= 0; j--) {
                for (int r = j + 1; r < q; r++) z[j] -= a[r + (xtx_len) j * q] * z[r];
                z[j] /= a[j + (xtx_len) j * q];
            }
        }
    }
}

void xtx_core_cell_transform(int p, int k, const int *map, int nrhs, const double *x,
                             int transpose, double *z)
{
    for (xtx_len j = 0; j < (xtx_len) p * k; j++)
        if (map[j] > p || map[j] < -p) xtx_error("invalid contrast index");
    xtx_zero(z, (xtx_len) p * nrhs);
    for (int h = 0; h < nrhs; h++, x += p, z += p)
        for (int i = 0; i < p; i++)
            for (int j = 0; j < k; j++) {
                int c = map[(xtx_len) i * k + j];
                if (!c) continue;
                int l = abs(c) - 1;
                if (transpose) z[l] += c > 0 ? x[i] : -x[i];
                else z[i] += c > 0 ? x[l] : -x[l];
            }
}

void xtx_core_pair_moments(int n, int q, const double *const *basis, const double *w,
                           int nblocks, const xtx_pair_block *blocks, double *out)
{
    int width = 1;
    for (int k = 0; k < nblocks; k++) if (blocks[k].terms > width) width = blocks[k].terms;
    const double **u = (const double **) xtx_alloc(width, sizeof(double *));
    const double **v = (const double **) xtx_alloc(width, sizeof(double *));
    for (int k = 0; k < nblocks; k++) {
        const xtx_pair_block *b = blocks + k;
        int m = b->m, t = b->terms;
        if (m < 1 || t < 1) xtx_error("invalid Gram block dimensions");
        for (int j = 0; j < t; j++) {
            int c = b->coordinates[j] - 1;
            if (c < 0 || c / q >= q) xtx_error("invalid Gram coordinate");
            u[j] = c % q ? basis[c % q] : NULL;
            v[j] = c / q ? basis[c / q] : NULL;
        }
        xtx_zero(out, (xtx_len) m * t);
        for (int i = 0; i < n; i++) {
            interrupt(i);
            int key = i;
            if (b->a) {
                if (b->a[i] < 1 || b->a[i] > b->na || b->b[i] < 1 || b->b[i] > b->nb)
                    xtx_error("invalid Gram code");
                key = b->a[i] - 1 + b->na * (b->b[i] - 1);
            }
            int group = b->ids ? b->ids[key] : 1;
            if (group < 1 || group > m) xtx_error("invalid Gram slot");
            double weight = w ? w[i] : 1, *z = out + group - 1;
            for (int j = 0; j < t; j++) {
                double r = v[j] ? weight * v[j][i] : weight;
                z[(xtx_len) j * m] += u[j] ? r * u[j][i] : r;
            }
        }
        out += (xtx_len) m * t;
    }
}
