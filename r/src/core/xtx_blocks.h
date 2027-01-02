/* Sums of products over a block of rows, and what bounds their error.

   Every kernel adds many cells at once and certifies them afterwards, from
   norms of the operands. No kernel keeps an error estimate per addition.
   The proofs are in notes/architecture/ARITHMETIC.md (Block kernels). */
#ifndef XTX_BLOCKS_H
#define XTX_BLOCKS_H
#include "xtx_core.h"
#include "xtx_arithmetic.h"

/* Columns of a packed row are padded to whole vectors of four. */
enum { XTX_BLOCK_LANES = 4 };
/* Row limit for a BLAS tile, out of n. For each pair of columns, tiles of t
   rows take n/t compensated additions. They also widen the bound of the
   result to some t 2^-53 |x||y|. At a target of 2^-26, two unrelated columns
   are then in doubt with probability 0.8 t 2^-27 sqrt(n), and take another
   pass over n rows. The sum n/t + 0.8 t 2^-27 sqrt(n) n is least here. */
static inline int xtx_tile_height(xtx_len n)
{
    double rows = sqrt(0x1p27/(0.8*sqrt((double)(n > 0 ? n : 1))));
    if (rows < 1) return 1;
    return rows < XTX_BLOCK_ROWS ? (int)rows : XTX_BLOCK_ROWS;
}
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

/* What is known of the weights, or of a column, in some rows. `least` is
   the smallest nonzero magnitude. */
typedef struct {
    double least, most;
    int positive, negative, finite;
} xtx_extent;
xtx_extent xtx_block_extent(const double *x, xtx_len m);
static inline void xtx_extent_join(xtx_extent *a, xtx_extent b)
{
    if (b.least < a->least) a->least = b.least;
    if (b.most > a->most) a->most = b.most;
    a->positive |= b.positive;
    a->negative |= b.negative;
    a->finite &= b.finite;
}

/* A dot product of any number of blocks, in two parts, and a bound of its
   error. The bound is zero if no operation rounded, and infinite if a term
   was not finite. It leaves out the underflow of products, below DBL_MIN for
   each row. `base` belongs to the kernel. Operands that are ones are NULL. */
typedef struct { double sum, error, bound, base; } xtx_wide;
/* A light sum of products takes half the time, if the operands are in the
   cache, and its bound is a multiple of an epsilon of the sum of |w x y|. The
   usual bound is a multiple of its square, and a careful one is thousands of
   times closer at twice the cost. */
enum xtx_effort { XTX_LIGHT, XTX_USUAL, XTX_CAREFUL };
void xtx_wide_dot(xtx_wide *s, const double *w, const double *x, const double *y, int m, enum xtx_effort effort);
void xtx_wide_merge(xtx_wide *s, const xtx_wide *v);

/* X' diag(w) Y of a tile, added to compensated cells (column major, p rows).
   Without y it is X' diag(w) X, and only the upper triangle counts. The
   `first` tile overwrites the cells. `work` has room for xtx_tile_work()
   doubles, or for xtx_strip_work() of them for each of several threads. */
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
static inline xtx_len xtx_strip_work(int p, int q)
{
    int step = xtx_strip(p);
    return (xtx_len)(q < step ? q : step)*(XTX_BLOCK_ROWS+(xtx_len)p);
}
/* One call computes all of X'X, which has no weight to multiply. */
static inline xtx_len xtx_tile_work(int p, int q, int plain)
{
    xtx_len strip = xtx_strip_work(p,q);
    return plain && (xtx_len)p*p > strip ? (xtx_len)p*p : strip;
}

/* Transpose a tile to rows of `stride` (a multiple of four), padded with zeros. */
void xtx_tile_rows(const double *x, int ld, int m, int p, int stride, double *rows);

/* Add a[i] * x[i,] to the cells of row index[i]. A row of the table holds
   `stride` sums, then their corrections. `mass` can get |h[i]|, the squared
   norm of the scale. With `residual`, products enter without error. `norms`
   can get the sum of squares of each column of x. */
void xtx_scatter_columns(double *table, double *mass, const int *index, const double *a, const double *h,
                         const double *x, int ld, int p, int stride, int m, int residual, double *norms);
/* One strip of sums and absolute sums, with optional group counts.
   Only rounded entries may treat a product lost to underflow as zero. */
void xtx_scatter_strip(double *table, double *count, const int *index, const double *w,
                       const double *x, int ld, int width, int m, int rounded);
/* Sets a bit of mask[i], for x[i] not zero. */
void xtx_nonzero_rows(uint64_t *mask, const double *x, int bit, int m);
/* A sum and a correction of zero can also come from a cancellation. A cell
   without any nonzero term gets minus zero for a correction, which no sum
   from a cleared table can leave there. */
static inline int xtx_blank_cell(double sum, double error)
{
    return sum == 0 && error == 0 && signbit(error);
}
/* The sums of such a table, `step` apart for each row, or NaN where a
   relative error can exceed the target, when it is below bound[j]*size[row].
   Returns the number of these marks. */
xtx_len xtx_table_totals(double *out, xtx_len step, const double *table, int p, int stride, const double *size,
                     const double *bound, xtx_len rows);

/* Sums by level of products w*x*y whose magnitudes are below 2^exponent.
   Each product is split at a fixed bit, so that the high parts of all rows add
   exactly. The low parts are too small for their rounding to matter. An empty
   cell has a low part of minus zero, which no row leaves there. */
typedef struct { double high, low; } xtx_split;
typedef struct {
    double *value, *low;   /* rounded products and what rounding lost */
    xtx_split *split;      /* of the last exponent */
    double tail;           /* sum of |low parts| of the split */
    int exponent, from;    /* the exponent of `split` */
    xtx_extent extent;
} xtx_terms;
void xtx_block_terms(xtx_terms *t, const double *w, const double *x, const double *y, int m);
void xtx_block_split(xtx_terms *t, int exponent, int m);
void xtx_scatter_split(xtx_split *cells, const int *index, const xtx_split *v, int m);
void xtx_scatter_count(xtx_split *cells, const int *index, int m);
/* A compensated addition per row. Negative indices are skipped. */
void xtx_scatter_dots(xtx_dot *cells, const int *index, const double *w, const double *x, const double *y, int m);
void xtx_empty_split(xtx_split *cells, xtx_len count);
/* Larger products need a coarser split, also of the sums so far. Returns the
   sum of the magnitudes that move to the low parts. */
double xtx_regrid_split(xtx_split *cells, xtx_len count, int exponent);
/* Sums of other rows with the same exponent. */
void xtx_join_split(xtx_split *totals, const xtx_split *cells, xtx_len count);

/* Compensated sums with their corrections, added to others. */
void xtx_join_cells(double *sum, double *error, const double *more, const double *low, xtx_len n);

/* The largest magnitude. A NaN is ignored. */
int xtx_block_finite(const double *x, int m);
double xtx_block_most(const double *x, int m);
void xtx_block_multiply(double *out, const double *x, const double *y, int m);

void xtx_block_scale(double *out, const double *x, const double *w, int m);

/* z_i += sum_j x_ij (y_ij + b_j), by column. */
void xtx_block_contract(double *z, const double *x, int ldx, const double *y, int ldy, const double *b, int p, int m);
/* z_i += u_i sum_j x_ij t_kj for the level k of row i. Both x and t are by
   row, `stride` and `width` apart, and padded to whole vectors. */
void xtx_rows_lookup(double *z, const double *rows, int stride, const double *table, int width,
                     const int *index, const double *u, int m);

/* Sum of |w| x^2, by column of a tile. */
void xtx_block_norms(double *norms, const double *x, int ld, int p, const double *w, int m);

/* Is every value a multiple of 2^grid, below 2^top in magnitude? */
int xtx_on_grid(const double *x, int m, int grid, int top);

/* Levels of a block of codes. Returns zero if a code is out of the domain. */
int xtx_block_levels(int *level, const int *codes, int origin, int domain, int m);

/* index[i] += step*level[i] */
void xtx_add_index(int *restrict index, const int *restrict level, int step, int m);

/* z += x*b, several columns at a time. */
void xtx_block_project(double *restrict z, const double *start, const double *const *x, const double *b, int p, int m);
void xtx_block_take(double *restrict z, const double *coef, const int *index, int m);
int xtx_block_accept(const double *z, double bound, int m);
/* z += u*coef[index], u can be NULL */
void xtx_block_lookup(double *restrict z, const double *coef, const int *index, const double *u, int m);

/* Exact sums of w*x*y by slot (NULL: a single sum). Negative slots are skipped. */
void xtx_exact_block(xtx_exact *cells, const int *slot, const double *w, const double *x, const double *y, int m);
void xtx_exact_merge(xtx_exact *s, const xtx_exact *v, int negative);

#endif
