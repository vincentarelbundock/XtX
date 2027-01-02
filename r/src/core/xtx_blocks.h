/* Sums of products over a block of rows.

   The operands decide the arithmetic, and never the values. Products of two
   numeric columns add up like those of BLAS within a block of rows. All other
   additions are compensated. No kernel bounds its error: a sum that is not
   finite is the only one to compute again. See ARITHMETIC.md. */
#ifndef XTX_BLOCKS_H
#define XTX_BLOCKS_H
#include "xtx_core.h"
#include "xtx_arithmetic.h"

/* Columns of a packed row are padded to whole vectors of four. */
enum { XTX_BLOCK_LANES = 4 };
/* Rows of a tile for BLAS. Its scaled columns stay in the second cache, and
   its sums have an error of some 512 roundings, whatever the number of rows. */
enum { XTX_TILE_ROWS = 512 };
static inline int xtx_padded(int width)
{
    return (width+XTX_BLOCK_LANES-1)/XTX_BLOCK_LANES*XTX_BLOCK_LANES;
}

/* Columns of a table of sums. Its rows are not a multiple of 256 bytes
   apart, which would map a column to a few sets of the cache. */
static inline int xtx_table_stride(int width)
{
    int stride = xtx_padded(width);
    return stride%16 ? stride : stride+XTX_BLOCK_LANES;
}

/* What is known of some values. `least` is the smallest nonzero magnitude. */
typedef struct {
    double least, most;
    int finite;
} xtx_extent;
xtx_extent xtx_block_extent(const double *x, xtx_len m);

/* Add a sum of w*x*y to a cell. Operands that are ones are NULL. A single
   operand adds up with compensation, and so do blocks of products. */
void xtx_block_dot(xtx_dot *cell, const double *w, const double *x, const double *y, int m);

/* X' diag(w) Y of a tile, added to compensated cells (column major, p rows).
   Without y it is X' diag(w) X, and only the upper triangle counts. The
   `first` tile overwrites the cells. Each worker sharing a tile needs
   xtx_tile_work() doubles. */
void xtx_tile_product(const double *x, int p, int ldx, const double *y, int q, int ldy, const double *w,
                      int m, int first, int threads, double *work, double *sum, double *error);
/* Columns of a tile for one call of BLAS, out of p. Strips of s columns make
   BLAS copy the columns on their left, p^2/(2s) in all, and compute p s/2
   products below the diagonal for nothing. With c products in the time of a
   copy, the sum is least at sqrt(c p). Vectors of four, two at a time, give
   c = 8. The minimum is flat: with a true c of 2 or 32 these two costs are a
   quarter above it. */
static inline int xtx_strip(int p)
{
    return xtx_padded((int)sqrt(8.*p));
}
/* A serial unweighted Gram uses one DSYRK. Every other product needs
   one strip of partials and only weighted strips need scaled columns. */
static inline xtx_len xtx_tile_work(int p, int q, int same, int weighted, int threads)
{
    if (same && !weighted && threads <= 1) return (xtx_len)p*p;
    int step = xtx_strip(p);
    return (xtx_len)(q < step ? q : step)*((xtx_len)p + (weighted ? XTX_TILE_ROWS : 0));
}

/* Transpose a tile to rows of `stride` (a multiple of four), padded with zeros. */
void xtx_tile_rows(const double *x, int ld, int m, int p, int stride, double *rows);

/* Add a[i] * x[i,] to the cells of row index[i]. A row of the table holds
   `stride` sums, then their corrections. */
void xtx_scatter_columns(double *table, const int *index, const double *a, const double *x, int ld, int p,
                         int stride, int m);
/* The sums of such a table, `step` apart for each row. Returns zero, or NaN
   if one is not finite. */
double xtx_table_totals(double *out, xtx_len step, const double *table, int p, int stride, xtx_len rows);

/* Sums by level of products w*x*y whose magnitudes are below 2^exponent.
   Each product is split at a fixed bit: the high parts of all rows add
   exactly, and the low ones are what a compensated sum would correct. */
typedef struct {
    double *value, *low;   /* rounded products and what rounding lost */
    xtx_dot *split;
    xtx_extent extent;
} xtx_terms;
void xtx_block_terms(xtx_terms *t, const double *w, const double *x, const double *y, int m);
void xtx_block_split(xtx_terms *t, int exponent, int m);
void xtx_scatter_split(xtx_dot *cells, const int *index, const xtx_dot *v, int m);
void xtx_scatter_count(xtx_dot *cells, const int *index, int m);
/* Larger products need a coarser split, also of the sums so far. */
void xtx_regrid_split(xtx_dot *cells, xtx_len count, int exponent);
/* Sums of other rows with the same exponent. */
void xtx_join_split(xtx_dot *totals, const xtx_dot *cells, xtx_len count);

/* Compensated sums with their corrections, added to others. */
void xtx_join_cells(double *sum, double *error, const double *more, const double *low, xtx_len n);

int xtx_block_finite(const double *x, int m);
void xtx_block_multiply(double *out, const double *x, const double *y, int m);

void xtx_block_scale(double *out, const double *x, const double *w, int m);

/* z_i += sum_j x_ij (y_ij + b_j), by column. */
void xtx_block_contract(double *z, const double *x, int ldx, const double *y, int ldy, const double *b, int p, int m);
/* z_i += u_i sum_j x_ij t_kj for the level k of row i. Both x and t are by
   row, `stride` and `width` apart, and padded to whole vectors. */
void xtx_rows_lookup(double *z, const double *rows, int stride, const double *table, int width,
                     const int *index, const double *u, int m);

/* Levels of a block of codes. Returns zero if a code is out of the domain. */
int xtx_block_levels(int *level, const int *codes, int origin, int domain, int m);

/* index[i] += step*level[i] */
void xtx_add_index(int *restrict index, const int *restrict level, int step, int m);

/* z += x*b, several columns at a time. */
void xtx_block_project(double *restrict z, const double *start, const double *const *x, const double *b, int p, int m);
void xtx_block_take(double *restrict z, const double *coef, const int *index, int m);
/* z += u*coef[index], u can be NULL */
void xtx_block_lookup(double *restrict z, const double *coef, const int *index, const double *u, int m);

/* Exact sums of w*x*y by slot (NULL: a single sum). Negative slots are skipped. */
void xtx_exact_block(xtx_exact *cells, const int *slot, const double *w, const double *x, const double *y, int m);
void xtx_exact_merge(xtx_exact *s, const xtx_exact *v, int negative);

#endif
