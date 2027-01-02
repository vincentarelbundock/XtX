/*
 *  XtX core: qr() of a design, from X'X and passes over the rows (Kata
 *  w0a0; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <float.h>
#include <math.h>
#include <string.h>
#include "xtx_core.h"
#include "xtx_arithmetic.h"

/* Thresholds of kappa^2, the squared condition number of the columns scaled to
   unit norm: coefficients are refined, a design is shifted (in memory), and
   passes over the data give the digits that X'X leaves out of a factor (more
   than about eight). */
#define XTX_QR_REFINE 64
#define XTX_QR_CENTER 1e6
#define XTX_QR_AGAIN 1e8
/* The most steps of refinement, and passes over the data. */
#define XTX_QR_STEPS 3
#define XTX_QR_PASSES 6
#define XTX_QR_BATCH 32  /* columns per host product or residual check */

/* A scaled sum of squares avoids overflowing or losing small columns
   when measuring suspect residuals. */
void xtx_core_col_norms(xtx_len nr, xtx_len nc, const double *v, double *o)
{
    for (xtx_len j = 0; j < nc; j++) {
	const double *c = v + j * nr;
	double scale = 0.0, ssq = 1.0;
	for (xtx_len i = 0; i < nr; i++) {
	    double a = fabs(c[i]);
	    if (a == 0.0) continue;
	    if (scale < a) {
		ssq = 1.0 + ssq * (scale / a) * (scale / a);
		scale = a;
	    } else {
		ssq += (a / scale) * (a / scale);
	    }
	}
	o[j] = scale * sqrt(ssq);
    }
}

double xtx_center_shift(xtx_len n, const double *x)
{
    if (n < 1) return 0.0;
    /* One pass over the distances to the first value, whose sums cancel little. */
    double s[4] = {0}, ss[4] = {0};
    xtx_len i = 0;
    for (; i + 4 <= n; i += 4)
	for (int j = 0; j < 4; j++) {
	    double d = x[i + j] - x[0];
	    s[j] += d;
	    ss[j] += d * d;
	}
    for (; i < n; i++) { double d = x[i] - x[0]; s[0] += d; ss[0] += d * d; }
    double sum = (s[0] + s[1]) + (s[2] + s[3]), mean = x[0] + sum / n;
    double var = n > 1 ? ((ss[0] + ss[1]) + (ss[2] + ss[3]) - sum * (sum / n)) / (n - 1) : 0.0;
    /* (a spread beyond the range of a double is no reason not to shift) */
    double sd = isfinite(var) && var > 0 ? sqrt(var) : 0.0;
    return isfinite(mean) && fabs(mean) > sd ? mean : 0.0;
}

/* Does b have the columns of a with numeric component d removed?
   Dropping a scalar leaves every column stride unchanged. A factor can
   have different contrasts in different terms, even at the same width. */
static int without_numeric(const sterm *a, int d, const sterm *b)
{
    if (b->nn != a->nn - 1 || b->nf != a->nf || b->count != a->count) return 0;
    for (int i = 0; i < b->nn; i++) {
        int j = i + (i >= d);
        if (a->nvar[j] != b->nvar[i] || a->nnc[j] != b->nnc[i] || a->nstride[j] != b->nstride[i]) return 0;
    }
    for (int f = 0; f < a->nf; f++) {
        if (a->fvar[f] != b->fvar[f] || a->nrc[f] != b->nrc[f] || a->fnc[f] != b->fnc[f] ||
            a->fstride[f] != b->fstride[f] || a->adj[f] != b->adj[f] || !a->cmap[f] != !b->cmap[f]) return 0;
        size_t n = a->nrc[f];
        if (a->cmap[f]) {
            if (a->cmap[f] != b->cmap[f] && memcmp(a->cmap[f], b->cmap[f], n * sizeof(int))) return 0;
        } else if (a->cm[f] != b->cm[f] && memcmp(a->cm[f], b->cm[f], n * a->fnc[f] * sizeof(double))) return 0;
    }
    return 1;
}

/* Index of an indicator row, including a dense encoding of that row.
   A zero row has no indicator (-1). Other contrasts are unsupported. */
static int indicator(const sterm *x, int level)
{
    if (x->cmap[0]) return x->cmap[0][level] < 0 ? -1 : x->cmap[0][level];
    int index = -1;
    for (int j = 0; j < x->count; j++) {
        double v = x->cm[0][level + (size_t) j * x->nrc[0]];
        if (v == 0.) continue;
        if (v != 1. || index >= 0) return -2;
        index = j;
    }
    return index;
}

/* The shift of a slope for a factor needs that contrast in the earlier
   columns. An index map represents any level function constant on each
   group of levels it maps to the same column. Put the value of the
   omitted level on the intercept and the differences on the indicators.
   Verify every level, including unused levels and repeated map entries. */
static int factor_shift(const sctx *S, int t, double *K)
{
    const sterm *a = &S->t[t];
    if (a->nn != 1 || a->nf != 1) return 0;
    const sterm *b = NULL;
    int intercept = -1;
    for (int u = 0; u < t; u++) {
        const sterm *x = &S->t[u];
        if (x->nn || !x->count) continue;
        if (!x->nf) intercept = x->off;
        else if (x->nf == 1 && x->fvar[0] == a->fvar[0] && x->adj[0] == a->adj[0] &&
                 x->nrc[0] == a->nrc[0]) b = x;
    }
    if (!b) return 0;
    const int *src = a->cmap[0];
    int n = a->nrc[0];
    if (intercept >= 0) {
        for (int i = 0; i < n; i++) if (indicator(b, i) == -1) {
            for (int c = 0; c < a->count; c++)
                K[intercept + (size_t) (a->off + c) * S->p] =
                    -(src ? src[i] == c : a->cm[0][i + (size_t) c * n]);
            break;
        }
    }
    for (int check = 0; check < 2; check++) {
        for (int i = 0; i < n; i++) {
            int index = indicator(b, i);
            if (index == -2) return 0;
            for (int c = 0; c < a->count; c++) {
                double *col = K + (size_t) (a->off + c) * S->p;
                double base = intercept < 0 ? 0. : -col[intercept];
                double value = src ? src[i] == c : a->cm[0][i + (size_t) c * n];
                if (check) {
                    double delta = index < 0 ? 0. : col[b->off + index];
                    if (base - delta != value) return 0;
                } else if (index >= 0) col[b->off + index] = base - value;
            }
        }
    }
    return 1;
}

/* Build the unit-shift transform for xtx_center_closed, one variable at
   a time. Replacing x by x-1 subtracts the earlier term without x, with
   all previous substitutions already applied to both terms. Thus x:z
   becomes x:z - z - (x - 1). If a term is missing, decline the entire shift. */
int xtx_center_terms(const sctx *S, int nv, const int *vars, double *K, int *member)
{
    size_t p = S->p;
    memset(K, 0, p * p * sizeof(double));
    memset(member, 0, p * nv * sizeof(int));
    for (size_t j = 0; j < p; j++) K[j * p + j] = 1.;
    for (int v = 0; v < nv; v++) {
        int found = 0;
        for (int t = 0; t < S->nt; t++) {
            const sterm *a = &S->t[t];
            if (!a->count) continue;
            for (int d = 0; d < a->nn; d++) {
                if (a->nvar[d] != vars[v]) continue;
                if (a->nnc[d] != 1 || member[(size_t) a->off * nv + v]) return 0;
                int u = 0;
                while (u < t && !without_numeric(a, d, &S->t[u])) u++;
                found = 1;
                for (int c = 0; c < a->count; c++) member[(size_t) (a->off + c) * nv + v] = 1;
                if (u == t) {
                    if (!factor_shift(S, t, K)) return 0;
                    continue;
                }
                for (int c = 0; c < a->count; c++) {
                    size_t j = a->off + c, k = S->t[u].off + c;
                    for (size_t i = 0; i <= k; i++) K[j * p + i] -= K[k * p + i];
                }
            }
        }
        if (!found) return 0;
    }
    return 1;
}

/* Each off-diagonal coefficient is K[i,j] times the product of shifts
   present in j but absent from i. Skip zeros before forming products. */
int xtx_center_closed(xtx_len p, xtx_len nv, const double *K, const int *membership,
                      const double *shift, double *out)
{
    for (xtx_len j = 0; j < p; j++) {
        for (xtx_len i = 0; i < p; i++) {
            xtx_len k = i + j * p;
            double x = i == j;
            if (i < j && K[k] != 0.) {
                /* An underflowed coefficient can multiply a large
                   earlier column and invalidate the change of basis.
                   Decline when a nonzero product loses its range. */
                long double prod = K[k];
                for (xtx_len v = 0; v < nv; v++) {
                    if (!membership[j * nv + v] || membership[i * nv + v]) continue;
                    if (shift[v] == 0.) { prod = 0.; break; }
                    prod *= shift[v];
                    if (!isfinite(prod) || fabsl(prod) < LDBL_MIN) return 0;
                }
                if (fabsl(prod) > DBL_MAX || (prod != 0. && fabsl(prod) < DBL_MIN)) return 0;
                x = (double) prod;
            }
            if (!isfinite(x)) return 0;
            out[k] = x;
        }
    }
    return 1;
}

/* From G = X'X, a squared residual norm is accurate only to rounding. A
   column whose residual is below this fraction of its squared norm, at
   least 100 times the rule of qr(), cannot be judged from G. (Nor can a
   column with large coefficients on the others: judge_error().) */
static double suspect_band(double tol)
{
    return fmax(1e-8, 100 * (tol * tol));
}

/* The relative error of an entry of G, from above: a few units of rounding,
   or, for sums added one row after the other whose errors have the same sign
   (few distinct values), up to about n / 25 units measured. */
static double gram_error(double n)
{
    return DBL_EPSILON * fmax(64, n / 16);
}

/* Judge k suspects (1-based) from their residual and column norms measured in
   the data: 0 for underflow, 1 when none is independent (the factorization
   stands), 2 when one is. */
static int recheck(const double *G, size_t stride, int k, const int *suspects, const double *res, const double *norm, double tol)
{
    int out = 1;
    for (int i = 0; i < k; i++) {
	if (norm[i] > 0 && !(G[(suspects[i] - 1) * stride] > 0)) return 0;
	/* dqrdc2 keeps a tie, but a zero residual never adds rank. */
	double ratio = norm[i] > 0 ? res[i] / norm[i] : 0;
	if (ratio > 0 && ratio >= tol) out = 2;
    }
    return out;
}

/* Do these residual norms judge k suspects?  res is the norm of the residual
   after a correction of the projection, step that of the correction and last
   that of the one before (the norm of the column for the first).  1 for yes,
   0 to correct once more, -1 when the corrections do not converge (X'X has
   lost the columns). */
static int settled(int k, const double *res, const double *norm, const double *step, const double *last, double tol)
{
    int out = 1;
    for (int i = 0; i < k; i++) {
	/* No projection has a smaller residual than the true one: dependent. */
	if (!(norm[i] > 0) || res[i] < tol * norm[i]) continue;
	/* The next correction would be about rate * step. */
	double rate = step[i] / last[i];
	if (step[i] <= 0.01 * res[i] && res[i] <= 1.5 * norm[i]) continue;
	if (!(rate < 0.5)) return -1;
	if (rate * step[i] > 0.1 * res[i]) out = 0;
    }
    return out;
}

/* One step of refinement: add the corrections db to the coefficients b (k x m),
   but for the responses whose correction is not finite.  Returns the relative
   size of the correction, or zero when there is no use for another step. */
static double update(int k, int m, double *b, const double *db, double last)
{
    double delta = 0, scale = DBL_MIN;
    for (int j = 0; j < m; j++, b += k, db += k) {
	int ok = 1;
	double change = 0, peak = 0;
	for (int i = 0; i < k; i++) if (!isfinite(b[i] + db[i])) ok = 0;
	for (int i = 0; i < k; i++) {
	    if (ok) {
		b[i] += db[i];
		if (fabs(db[i]) > change) change = fabs(db[i]);
	    }
	    if (fabs(b[i]) > peak) peak = fabs(b[i]);
	}
	if (peak > scale) scale = peak;
	if (change > delta) delta = change;
    }
    double size = delta / scale;
    return size > 64 * DBL_EPSILON && size <= 0.25 * last ? size : 0;
}

/* (four sums, which the compiler puts in registers side by side) */
static double dot(int n, const double *x, const double *y)
{
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
	s0 += x[i] * y[i];
	s1 += x[i + 1] * y[i + 1];
	s2 += x[i + 2] * y[i + 2];
	s3 += x[i + 3] * y[i + 3];
    }
    for (; i < n; i++) s0 += x[i] * y[i];
    return s0 + s1 + s2 + s3;
}

/* R'x = b and R x = b, in place, for the leading e columns of R (k rows). */
static void solve_trans(int e, int k, const double *R, double *x)
{
    for (int a = 0; a < e; a++) {
	const double *ra = R + (size_t) a * k;
	x[a] = (x[a] - dot(a, ra, x)) / ra[a];
    }
}

static void solve_upper(int e, int k, const double *R, double *x)
{
    for (int a = e - 1; a >= 0; a--) {
	const double *ra = R + (size_t) a * k;
	x[a] = ra[a] != 0 ? x[a] / ra[a] : 0; /* (zero: a column found dependent, without a part in Z) */
	for (int i = 0; i < a; i++) x[i] -= ra[i] * x[a];
    }
}

static void solve_normal(int e, int k, const double *R, double *x) /* R'R x = b */
{
    if (xtx_check_interrupt) xtx_check_interrupt();
    solve_trans(e, k, R, x);
    solve_upper(e, k, R, x);
}

static void solve_columns(int k, int m, const double *R, double *B) /* for the m columns of B */
{
    xtx_dtrsm("L", "U", "T", "N", k, m, 1, R, k, B, k);
    xtx_dtrsm("L", "U", "N", "N", k, m, 1, R, k, B, k);
}

/* The upper Cholesky factor of A (n x n, in place, the rest of A set to zero),
   or 0 when A is not positive definite. */
static int chol_upper(int n, double *A)
{
    for (int j = 0; j < n - 1; j++) memset(A + j * ((size_t) n + 1) + 1, 0, sizeof(double) * (size_t) (n - 1 - j));
    return xtx_dpotrf("U", n, A, n) == 0;
}

/* The squared condition number, in the 1-norm, of the columns of an upper
   triangular R (k x k, in ld rows) scaled to unit norm.  |R^-1| is an
   estimate, that of LAPACK's dtrcon(): the largest |R^-1 x| of a few unit
   vectors, each the most promising after the last one (Higham 1988, "FORTRAN
   codes for estimating the one-norm of a real or complex matrix").  Infinite
   when R is singular. */
static double kappa2(int k, int ld, const double *R)
{
    size_t k1 = k;
    void *mark = xtx_mark();
    double *A = (double *) xtx_alloc(k1 * k + 1, sizeof(double)), *x = (double *) xtx_alloc(k1 + 1, sizeof(double));
    double *sign = (double *) xtx_alloc(k1 + 1, sizeof(double)), size = 0, est = 0;
    for (int j = 0; j < k; j++) {
	const double *r = R + (size_t) j * ld;
	double norm = sqrt(dot(j + 1, r, r));
	for (int i = 0; i <= j; i++) A[i + j * k1] = r[i] / norm;
	size = r[j] > 0 ? fmax(size, xtx_sum_abs(j + 1, A + j * k1)) : INFINITY;
	x[j] = 1. / k;
	sign[j] = 0;
    }
    for (int it = 1, unit = -1; it <= 5 && size < INFINITY; it++) {
	double old = est;
	int same = 1, next = 0;
	solve_upper(k, k, A, x);
	est = xtx_sum_abs(k, x);
	for (int i = 0; i < k; i++) {
	    double s = x[i] >= 0 ? 1 : -1;
	    if (s != sign[i]) same = 0;
	    x[i] = sign[i] = s;
	}
	if (k == 1 || same || (it > 1 && est <= old)) break;
	solve_trans(k, k, A, x);
	for (int i = 1; i < k; i++) if (fabs(x[i]) > fabs(x[next])) next = i;
	if (unit >= 0 && x[unit] == fabs(x[next])) break;
	memset(x, 0, sizeof(double) * k1);
	x[unit = next] = 1;
    }
    if (k > 1 && size < INFINITY) { /* (a last vector, against an unlucky start) */
	for (int i = 0; i < k; i++) x[i] = (i % 2 ? -1 : 1) * (1 + (double) i / (k - 1));
	solve_upper(k, k, A, x);
	double other = 2 * xtx_sum_abs(k, x) / (3. * k);
	if (other > est) est = other;
    }
    xtx_release(mark);
    double kappa = size * est;
    return kappa < INFINITY ? kappa * kappa : INFINITY;
}

/* The rounding error of d = G[j, j] - x'x, where x = R11^-T G[acc, j]. With b
   = R11^-1 x the coefficients of column j on those taken, d = G[j, j] - 2
   b'G[acc, j] + b'G[acc, acc] b, whose terms have the size of (|x_j| + sum_a
   |b_a| |x_a|)^2. After two columns that differ by 1e-4 of their size, b is
   about 1e4, and rounding passes for a residual above suspect_band().
   b (k values): scratch. */
static double judge_error(int p, int k, double n, const double *G, int j, const int *acc,
			  const double *R, const double *x, double *b)
{
    double size = sqrt(G[j + (xtx_len) j * p]);
    memcpy(b, x, sizeof(double) * (size_t) k);
    solve_upper(k, p, R, b);
    for (int a = 0; a < k; a++) size += fabs(b[a]) * sqrt(G[acc[a] + (xtx_len) acc[a] * p]);
    return gram_error(n) * size * size;
}

/* Pivoted Cholesky factor of G = X'X (p x p) with the limited column
   pivoting of LINPACK's dqrdc2 (as in qr() and lm()): columns are taken in
   order, and a column that fails the rule below is moved to the end, after
   the columns already moved.  As in dqrdc2, columns are tested only until
   min(n, p) columns are taken; the rest stay in place.

   Rule: column j, whose squared residual norm after projection on the
   columns already taken is d, is taken when d >= tol^2 * G[j, j] > 0
   (dqrdc2 keeps a column whose residual norm equals tol times its norm).

   Suspects: a column with d <= suspect_band() * G[j, j], or d within its
   rounding error (judge_error()), cannot be judged from G (nor can a zero
   norm in G, which can be underflow).  Such a column is provisionally moved
   and listed in the result for the caller to check, with recheck(), but for
   one known to be zero.

   Output: R (p x p, column-major) is upper triangular in pivoted order, with
   zeros below the diagonal and in the block of the moved columns' residuals;
   pivot (p values) and suspects (*nsus values) are 1-based; the return value
   is the rank.  Scratch memory comes from xtx_alloc(). */
static int chol_pivot(int p, const double *G, double tol, double n, int trust_zeros,
		      double *R, int *pivot, int *suspects, int *nsus)
{
    double band = suspect_band(tol);
    int p1 = p > 0 ? p : 1, lup = n < p ? (int) n : p;
    int *acc = (int *) xtx_alloc(p1, sizeof(int));
    int *rej = (int *) xtx_alloc(p1, sizeof(int));
    double *coef = (double *) xtx_alloc(p1, sizeof(double));
    int k = 0, nrej = 0, ns = 0, j = 0;

    /* Both triangular solves can take cubic time. Poll between columns,
       outside the dot products. */
    for (; j < p && k < lup; j++) {
	if (xtx_check_interrupt && j % 8 == 0) xtx_check_interrupt();
	double gjj = G[j + (xtx_len) j * p];
	if (gjj == 0 && trust_zeros) {
	    rej[nrej++] = j;
	    continue;
	}
	/* Solve in the next free column. Rejected columns are overwritten. */
	double *x = R + (size_t) k * p;
	for (int a = 0; a < k; a++) x[a] = G[acc[a] + (xtx_len) j * p];
	solve_trans(k, p, R, x);
	double d = gjj - dot(k, x, x);
	if (d <= band * gjj || d <= judge_error(p, k, n, G, j, acc, R, x, coef)) {
	    suspects[ns++] = j + 1;
	} else if (gjj > 0.0 && isfinite(d)) {
	    x[k] = sqrt(d);
	    memset(x + k + 1, 0, sizeof(double) * (p - k - 1));
	    acc[k++] = j;
	    continue;
	}
	rej[nrej++] = j;
    }

    /* columns not taken, in pivoted order (untested, then moved):
       R12 = R11^-T G[acc, j] */
    for (int a = 0; a < k; a++) pivot[a] = acc[a] + 1;
    for (int q = j; q < p; q++) pivot[q - nrej] = q + 1;
    for (int q = 0; q < nrej; q++) pivot[p - nrej + q] = rej[q] + 1;
    for (int q = k; q < p; q++) {
	if (xtx_check_interrupt && q % 8 == 0) xtx_check_interrupt();
	int j = pivot[q] - 1;
	double *col = R + (xtx_len) q * p;
	memset(col + k, 0, sizeof(double) * (p - k));
	for (int a = 0; a < k; a++) col[a] = G[acc[a] + (xtx_len) j * p];
	solve_trans(k, p, R, col);
    }
    *nsus = ns;
    return k;
}

/* ------------------------------------------------------------------------
   The factor of badly conditioned columns.  X'X loses kappa^2 * eps of their
   factor R (kappa: the condition number of the columns scaled to unit norm),
   a QR of the rows kappa * eps.  The normal equations of Z = X R^-1, whose
   columns are nearly orthonormal, lose eps only: with Z'Z = C'C, X = Z C^-1
   (C R) has the factor C R (Cholesky QR done twice: Yamamoto et al. 2015,
   "Roundoff error analysis of the CholeskyQR2 algorithm").

   Only the columns that need it get a column of Z.  The k columns are put in
   the order easy, hard (split()); X'X gives the factor E'E of the easy
   ones, whatever their number (the indicators of a factor), and

       X_easy = Q E,   X_hard = Q F + Z T,   R = [E F; 0 T],

   where each pass measures Z = X W in the data, W the last columns of R^-1,
   and takes from it what X'X had lost: Q'Z, which should be 0, and Z'Z, which
   should be I (pass()).
   ------------------------------------------------------------------------ */

/* The upper Cholesky factor of S (h x h, in place).  A pivot within its
   rounding error low[j] takes this value instead, and its row, which is
   rounding too, is zero: any factor will do before the next pass.  (low is
   overwritten: negative for the other pivots.) */
static void chol_low(int h, double *S, double *low)
{
    for (int j = 0; j < h; j++) {
	double *sj = S + (size_t) j * h;
	for (int i = 0; i < j; i++) {
	    const double *si = S + (size_t) i * h;
	    sj[i] = low[i] < 0 ? (sj[i] - dot(i, si, sj)) / si[i] : 0;
	}
	double d = sj[j] - dot(j, sj, sj);
	sj[j] = sqrt(d > low[j] ? d : low[j]);
	if (d > low[j]) low[j] = -1;
	for (int i = j + 1; i < h; i++) sj[i] = 0;
    }
}

/* W (k x h, rows in the order of G): the last h columns of R^-1. */
static void hard_basis(int k, int h, const double *R, const int *order, double *W, double *x)
{
    int e = k - h;
    for (int j = 0; j < h; j++) {
	memset(x, 0, sizeof(double) * (size_t) k);
	x[e + j] = 1;
	solve_upper(e + j + 1, k, R, x);
	for (int a = 0; a < k; a++) W[order[a] - 1 + (size_t) j * k] = x[a];
    }
}

/* Can split() only return zero? For the original unpivoted Cholesky
   factor, bound both induced norms of D R^-1 by triangular substitution
   with absolute off-diagonal entries. D contains the column norms.
   This bounds the inverse of the normalized Gram without forming it.
   See notes/architecture/opportunities/qr.md for the rounding allowance. */
static int easy_columns(int p, const double *G, const double *R)
{
    double g = (2. * p + 12) * DBL_EPSILON, loss = p * g;
    if (32 * loss >= 1) return 0;
    double *b = xtx_alloc(p, sizeof(double));
    double one = 0, inf = 0;
    for (int j = 0; j < p; j++) {
        const double *r = R + (size_t) j * p;
        double s = sqrt(G[j * ((size_t)p + 1)]);
        for (int i = 0; i < j; i++) s += fabs(r[i]) * b[i];
        b[j] = s / r[j];
        if (!(b[j] > 0 && isfinite(b[j]))) return 0;
        one = fmax(one, b[j]);
    }
    for (int i = 0; i < p; i++) b[i] = 1;
    for (int j = p - 1; j >= 0; j--) {
        const double *r = R + (size_t) j * p;
        double x = b[j] / r[j], s = x * sqrt(G[j * ((size_t)p + 1)]);
        if (!(s > 0 && isfinite(s))) return 0;
        inf = fmax(inf, s);
        for (int i = 0; i < j; i++) b[i] += fabs(r[i]) * x;
    }
    double lower = ((1 - loss) / one) * ((1 - loss) / inf);
    return lower > 32 * loss + (1 + 8 * g) / XTX_QR_CENTER;
}

static int split(int k, const double *G, double *R, int *order, double *W)
{
    size_t k1 = k;
    double *norm = (double *) xtx_alloc(k + 1, sizeof(double));
    double *x = (double *) xtx_alloc(k + 1, sizeof(double)), *b = (double *) xtx_alloc(k + 1, sizeof(double));
    int *hard = (int *) xtx_alloc(k + 1, sizeof(int));
    int e = 0, h = 0;
    for (int j = 0; j < k; j++) {
	norm[j] = sqrt(G[j * (k1 + 1)]);
	if (!(norm[j] > 0) || !isfinite(norm[j])) return -1;
    }
    memset(R, 0, sizeof(double) * k1 * k);
    /* A column is easy when its column of E^-1, (-b, 1) / sqrt(d) with b its
       coefficients on the easy ones before it, is not large.  E^-1 is then
       not either, and X'X gives E. */
    for (int j = 0; j < k; j++) {
	if (xtx_check_interrupt && j % 8 == 0) xtx_check_interrupt();
	for (int a = 0; a < e; a++) x[a] = G[order[a] - 1 + j * k1] / norm[order[a] - 1] / norm[j];
	solve_trans(e, k, R, x);
	double d = 1 - dot(e, x, x);
	memcpy(b, x, sizeof(double) * (size_t) e);
	solve_upper(e, k, R, b);
	if (d > 0 && 1 + dot(e, b, b) <= XTX_QR_CENTER * d) {
	    memcpy(R + e * k1, x, sizeof(double) * (size_t) e);
	    R[e * (k1 + 1)] = sqrt(d);
	    order[e++] = j + 1;
	} else {
	    hard[h++] = j;
	}
    }
    double *S = (double *) xtx_alloc((size_t) h * h + 1, sizeof(double)), *low = (double *) xtx_alloc(h + 1, sizeof(double));
    for (int i = 0; i < h; i++) {
	int j = hard[i];
	double *f = R + (e + i) * k1, size = 1;
	order[e + i] = j + 1;
	for (int a = 0; a < e; a++) f[a] = G[order[a] - 1 + j * k1] / norm[order[a] - 1] / norm[j];
	solve_trans(e, k, R, f);
	memcpy(b, f, sizeof(double) * (size_t) e);
	solve_upper(e, k, R, b);
	for (int a = 0; a < e; a++) size += fabs(b[a]);
	low[i] = DBL_EPSILON * size * size;
	for (int l = 0; l <= i; l++)
	    S[l + (size_t) i * h] = G[hard[l] + j * k1] / norm[hard[l]] / norm[j] - dot(e, R + (e + l) * k1, f);
    }
    chol_low(h, S, low);
    for (int i = 0; i < h; i++) memcpy(R + (e + i) * k1 + e, S + (size_t) i * h, sizeof(double) * (size_t) h);
    for (int c = 0; c < k; c++)
	for (int a = 0; a <= c; a++) R[a + c * k1] *= norm[order[c] - 1];
    hard_basis(k, h, R, order, W, x);
    return h;
}

static int pass(int k, int h, double tol, const int *order, const double *P, double *W, double *R)
{
    int e = k - h, again = 0;
    size_t k1 = k, h1 = h;
    double *x = (double *) xtx_alloc(k + 1, sizeof(double));
    double *D = (double *) xtx_alloc(e * h1 + 1, sizeof(double));
    double *S = (double *) xtx_alloc(h1 * h1 + 1, sizeof(double)), *low = (double *) xtx_alloc(h1 + 1, sizeof(double));
    double *norm = (double *) xtx_alloc(k1 + 1, sizeof(double));
    for (int a = 0; a < k; a++) norm[a] = sqrt(dot(a + 1, R + a * k1, R + a * k1));
    /* D = Q'Z and S = Z'Z - D'D, from X'Z = P: Q'Z = E^-T X_easy'Z and
       Z'Z = W'X'Z (whose rounding error, of the size of W, is that of Z) */
    for (int j = 0; j < h; j++) {
	double *d = D + (size_t) j * e;
	if (xtx_check_interrupt && j % 8 == 0) xtx_check_interrupt();
	for (int a = 0; a < e; a++) d[a] = P[order[a] - 1 + j * k1];
	solve_trans(e, k, R, d);
    }
    for (int j = 0; j < h; j++) {
	int dead = R[(e + j) * (k1 + 1)] == 0;
	double size = 0;
	for (int i = 0; i <= j; i++) {
	    double s = (dot(k, W + i * k1, P + j * k1) + dot(k, W + j * k1, P + i * k1)) / 2;
	    s -= dot(e, D + (size_t) i * e, D + (size_t) j * e);
	    S[i + j * h1] = s;
	    if (!isfinite(s)) return -1;
	    if (!dead && fabs(s - (i == j)) > 0.1) again = 1;
	}
	for (int a = 0; a < e; a++) if (fabs(D[a + (size_t) j * e]) > 0.1) again = 1;
	for (int a = 0; a < k; a++) size += fabs(W[order[a] - 1 + j * k1]) * norm[a];
	low[j] = dead ? 0 : DBL_EPSILON * size * fmax(1, sqrt(fabs(S[j + j * h1])));
    }
    chol_low(h, S, low);
    /* F + D T and C T, from the last column (T is upper triangular) */
    for (int j = h - 1; j >= 0; j--) {
	double *f = R + (e + j) * k1, *t = f + e;
	for (int a = 0; a <= j; a++) {
	    const double *d = D + (size_t) a * e;
	    for (int i = 0; i < e; i++) f[i] += d[i] * t[a];
	}
	for (int i = 0; i <= j; i++) {
	    double s = 0;
	    for (int a = i; a <= j; a++) s += S[i + a * h1] * t[a];
	    x[i] = s;
	}
	memcpy(t, x, sizeof(double) * (size_t) (j + 1));
	/* A residual that counts as zero: the column has no part in Z, and
	   those after it lose what they had on it. */
	if (t[j] != 0 && t[j] <= norm[e + j] * fmax(1e-4 * tol, 64 * DBL_EPSILON)) {
	    for (int i = j; i < h; i++) R[e + j + (e + i) * k1] = 0;
	    if (j < h - 1) again = 1;
	}
    }
    hard_basis(k, h, R, order, W, x);
    return again;
}

/* The rule of lm() on the m columns of the k x m factor A (which have the
   inner products of those of X), by the Householder steps of dqrdc2. */
static int rule(int k, int m, int p, const int *cols, double n, double tol, double *A, int *pivot)
{
    size_t k1 = k;
    int lup = n < p ? (int) n : p, r = 0;
    double *norm = (double *) xtx_alloc(m + 1, sizeof(double));
    int *kept = (int *) xtx_alloc(p + 1, sizeof(int));
    for (int j = 0; j < m; j++) norm[j] = sqrt(dot(k, A + j * k1, A + j * k1));
    memset(kept, 0, sizeof(int) * (size_t) p);
    for (int j = 0; j < m && r < lup; j++) {
	if (xtx_check_interrupt && j % 8 == 0) xtx_check_interrupt();
	double *v = A + j * k1, size = r < k ? sqrt(dot(k - r, v + r, v + r)) : 0;
	/* (dqrdc2 keeps a tie, here one to rounding) */
	if (!(size > 0 && size >= tol * (1 - 64 * DBL_EPSILON) * norm[j])) continue;
	double d = v[r] > 0 ? -size : size; /* (H v = d e_r) */
	v[r] -= d;
	double scale = dot(k - r, v + r, v + r) / 2;
	for (int c = j + 1; c < m; c++) {
	    double *w = A + c * k1, f = dot(k - r, v + r, w + r) / scale;
	    for (int i = r; i < k; i++) w[i] -= f * v[i];
	    if (d < 0) w[r] = -w[r]; /* (a positive diagonal) */
	}
	/* The column of the factor, in the place of one done with (r <= j). */
	double *u = A + r * k1;
	if (u != v) memcpy(u, v, sizeof(double) * (size_t) r);
	u[r] = size;
	for (int i = r + 1; i < k; i++) u[i] = 0;
	pivot[r] = cols ? cols[j] : j + 1;
	kept[pivot[r++] - 1] = 1;
    }
    /* Then the columns not tested, after the last of min(n, p) taken, and
       those moved. */
    int last = r == lup ? (r ? pivot[r - 1] : 0) : p, at = r;
    for (int j = last; j < p; j++) pivot[at++] = j + 1;
    for (int j = 0; j < last; j++)
	if (!kept[j]) pivot[at++] = j + 1;
    return r;
}

/* ------------------------------------------------------------------------
   qr() of a design.  The host forms the products with the design; which ones,
   and what follows from them, is decided here.
   ------------------------------------------------------------------------ */

typedef struct {
    xtx_qr_ask *ask;
    void *host;
    int p;
} design;

/* P = X'(X W) for the coefficients W (k x h) of k columns of X, or of the
   shifted design, one batch at a time. */
static void products(const design *D, int shifted, int k, const int *cols, int h, const double *W, double *P)
{
    size_t p = D->p, k1 = k;
    void *mark = xtx_mark();
    double *M = (double *) xtx_alloc(p * (h < XTX_QR_BATCH ? h : XTX_QR_BATCH), sizeof(double));
    for (int i = 0; i < h; i += XTX_QR_BATCH) {
	int b = h - i < XTX_QR_BATCH ? h - i : XTX_QR_BATCH;
	memset(M, 0, sizeof(double) * p * b);
	for (int u = 0; u < b; u++)
	    for (int a = 0; a < k; a++) M[cols[a] - 1 + u * p] = W[a + (i + u) * k1];
	D->ask(D->host, shifted ? "shifted products" : "products", b, M, M, p * b);
	for (int u = 0; u < b; u++)
	    for (int a = 0; a < k; a++) P[a + (i + u) * k1] = M[cols[a] - 1 + u * p];
    }
    xtx_release(mark);
}

/* Residual and column norms of m <= XTX_QR_BATCH suspects for recheck(): project them
   on the columns accepted before each, and correct the projection from the
   data until the residuals are settled (once, but for columns that X'X barely
   tells apart); infinite when they never are. */
static void residuals(const design *D, const double *G, const double *R, int rank, const int *pivot,
		      int m, const int *suspects, double tol, double *res, double *norm)
{
    size_t p = D->p;
    void *mark = xtx_mark();
    double *M = (double *) xtx_alloc(p * m * 2, sizeof(double)), *H = (double *) xtx_alloc(p * m, sizeof(double));
    double *x = (double *) xtx_alloc(p, sizeof(double)), step[XTX_QR_BATCH], last[XTX_QR_BATCH], all[2 * XTX_QR_BATCH];
    int before[XTX_QR_BATCH], zero = 0, done = 0;
    memset(M, 0, sizeof(double) * p * m * 2);
    for (int u = 0; u < m; u++) {
	int j = suspects[u] - 1, a = 0;
	for (; a < rank && pivot[a] <= j; a++) x[a] = G[pivot[a] - 1 + j * p];
	solve_normal(a, D->p, R, x);
	before[u] = a;
	while (a--) M[pivot[a] - 1 + u * p] = -x[a];
	M[j + u * p] = 1;
	/* A column's norm is sqrt(G[j, j]), accurate to rounding, unless G[j, j]
	   is zero (possibly underflow): then it comes from the data. */
	norm[u] = last[u] = sqrt(G[j * (p + 1)]);
	if (norm[u] == 0) M[j + (m + zero++) * p] = 1;
    }
    for (int first = 1; !done; first = 0) {
	D->ask(D->host, "products", m, M, H, p * m);
	for (int u = 0; u < m; u++) {
	    double *w = M + u * p, *h = H + u * p, sum = 0;
	    for (int a = 0; a < before[u]; a++) x[a] = h[pivot[a] - 1];
	    solve_normal(before[u], D->p, R, x);
	    for (int a = 0; a < before[u]; a++) {
		w[pivot[a] - 1] -= x[a];
		sum += h[pivot[a] - 1] * x[a];
	    }
	    step[u] = sqrt(fabs(sum));
	}
	D->ask(D->host, "norms", m + zero, M, all, m + zero);
	for (int u = 0, z = 0; u < m; u++) {
	    res[u] = all[u];
	    if (first && norm[u] == 0) norm[u] = last[u] = all[m + z++];
	}
	done = settled(m, res, norm, step, last, tol);
	if (!done) for (int u = 0; u < m; u++) last[u] = step[u];
    }
    for (int u = 0; done < 0 && u < m; u++) res[u] = INFINITY;
    xtx_release(mark);
}

/* The pivoted Cholesky factor of G = X'X with lm()'s rule (chol_pivot()), whose
   suspects are judged from the data.  Returns the rank, or -1 when a square
   overflows or underflows, so that X'X has lost the scale of a column.  *loss
   is the kappa^2 of the columns kept, or infinite when a suspect is
   independent, so that X'X does not tell the rank. */
static int gram_factor(const design *D, int remote, const double *G, double tol, double n,
		       double *R, int *pivot, double *loss, int *unpivoted)
{
    int p = D->p, blocked = p > 0 && n >= p, m = 0, z = 0;
    size_t p1 = p;
    double smallest = -1, res[XTX_QR_BATCH], norm[XTX_QR_BATCH];
    for (int j = 0; j < p; j++) {
	double d = G[j * (p1 + 1)];
	/* Only a design in memory can be factored in another way. */
	if (!remote && (d > 1e280 || (d > 0 && d < 1e-280))) return -1;
	if (!(d > 0)) blocked = 0;
	/* A zero norm needs no recheck if underflow is ruled out. */
	if (d == 0 && !remote && smallest < 0) D->ask(D->host, "smallest", 0, NULL, &smallest, 1);
    }
    /* A design of full rank needs no pivoting: its factor by blocks is
       taken when it leaves no column in doubt, with an extra margin above the
       band of suspects for differences in rounding.  With R's columns scaled
       to unit norm, judge_error() leaves none when |R^-1|_1^2 < 1 /
       gram_error(), and |R^-1|_1 <= kappa. */
    if (blocked) {
	memcpy(R, G, sizeof(double) * p1 * p);
	int ok = chol_upper(p, R);
	for (int j = 0; ok && j < p; j++) {
	    if (!(R[j * (p1 + 1)] > sqrt(2 * suspect_band(tol) * G[j * (p1 + 1)]))) ok = 0;
	    pivot[j] = j + 1;
	}
	if (ok && (*loss = kappa2(p, p, R)) < 1 / gram_error(n)) {
            *unpivoted = 1;
            return p;
        }
    }
    int *found = xtx_alloc(p1 + 1, sizeof(int));
    int trust_zeros = smallest > 0 && smallest * smallest > 1e-300;
    int rank = chol_pivot(p, G, tol, n, trust_zeros, R, pivot, found, &m);
    /* Blocks of suspects, those with a zero norm first, until one is
       independent. */
    int *suspects = xtx_alloc((size_t) m + 1, sizeof(int));
    for (int i = 0; i < m; i++) if (G[(found[i] - 1) * (p1 + 1)] == 0) suspects[z++] = found[i];
    for (int i = 0; i < m; i++) if (G[(found[i] - 1) * (p1 + 1)] != 0) suspects[z++] = found[i];
    for (int i = 0; i < m; i += XTX_QR_BATCH) {
	int b = m - i < XTX_QR_BATCH ? m - i : XTX_QR_BATCH;
	residuals(D, G, R, rank, pivot, b, suspects + i, tol, res, norm);
	int verdict = recheck(G, p1 + 1, b, suspects + i, res, norm, tol);
	if (verdict == 0) return -1;
	if (verdict == 2) {
	    *loss = INFINITY;
	    return rank;
	}
    }
    *loss = rank ? kappa2(rank, p, R) : 0;
    return rank;
}

/* B T^-1 in place, for B with k columns of m rows and T the unit upper
   triangular T[cols, cols] of p rows, most entries of which are zero. */
static void unshift(int m, int k, const int *cols, int p, const double *T, double *B)
{
    for (int j = 1; j < k; j++) {
	double *b = B + (size_t) j * m;
	for (int i = 0; i < j; i++) {
	    double t = T[cols[i] - 1 + (cols[j] - 1) * (size_t) p];
	    if (t == 0) continue;
	    for (int r = 0; r < m; r++) b[r] -= t * B[r + (size_t) i * m];
	}
    }
}

/* T and X~'X~ of the shifted design X~ = X T, or 0 without one. */
static int shift(const design *D, double **T, double **Gs)
{
    size_t p2 = (size_t) D->p * D->p;
    *T = (double *) xtx_alloc(p2 + 1, sizeof(double));
    if (!D->ask(D->host, "shift", 0, NULL, *T, p2)) return 0;
    *Gs = (double *) xtx_alloc(p2 + 1, sizeof(double));
    return D->ask(D->host, "shifted gram", 0, NULL, *Gs, p2) &&
	xtx_core_all_finite(*Gs, p2);
}

/* in[j] is 1 for the first `rank` columns of the pivot, 0 for the others. */
static void kept(int p, int rank, const int *pivot, int *in)
{
    memset(in, 0, sizeof(int) * (size_t) p);
    for (int j = 0; j < rank; j++) in[pivot[j] - 1] = 1;
}

/* Do the columns `in` of X~ use no other column of X? */
static int apart(int p, const double *T, const int *in)
{
    for (int j = 0; j < p; j++)
	for (int i = 0; in[j] && i < p; i++)
	    if (!in[i] && T[i + j * (size_t) p] != 0) return 0;
    return 1;
}

int xtx_qr_factor(xtx_qr_ask *ask, void *host, int p, double tol, int remote,
		  double *R, int *pivot, double *G, double *Rt, int *centered)
{
    const design D = {ask, host, p};
    size_t p1 = p;
    double *T = NULL, *Gs = NULL, n = 0;
    int *cols = (int *) xtx_alloc(p1 + 1, sizeof(int)), *in = (int *) xtx_alloc(p1 + 1, sizeof(int)), k = 0;
    for (int j = 0; j < p; j++) cols[j] = j + 1;
    *centered = 0;

    /* A remote design is summed once, shifted when it can be: X'X = T^-T (X~'X~)
       T^-1 follows.  A numeric variable far from zero makes X'X nearly
       singular, and the shifted one is well conditioned. */
    int shifted = remote && shift(&D, &T, &Gs);
    if (shifted) {
	double *A = (double *) xtx_alloc(p1 * p + 1, sizeof(double));
	memcpy(A, Gs, sizeof(double) * p1 * p);
	unshift(p, p, cols, p, T, A);
	for (int j = 0; j < p; j++) for (int i = 0; i < p; i++) G[i + j * p1] = A[j + i * p1];
	unshift(p, p, cols, p, T, G);
	for (int j = 0; j < p; j++)
	    for (int i = 0; i < j; i++) G[i + j * p1] = G[j + i * p1] = (G[i + j * p1] + G[j + i * p1]) / 2;
    } else {
	ask(host, "gram", 0, NULL, G, p1 * p);
    }
    if (!xtx_core_all_finite(G, p1 * p)) return XTX_QR_NOT_FINITE;
    ask(host, "rows", 0, NULL, &n, 1);
    double loss;
    int unpivoted = 0;
    int rank = gram_factor(&D, remote, G, tol, n, R, pivot, &loss, &unpivoted);
    if (rank < 0) return XTX_QR_NO_FACTOR;
    int sure = loss < INFINITY;
    if (sure && rank == 0) return 0;

    /* The normal equations lose about kappa^2 * eps (kappa: the condition number
       of X with columns scaled to unit norm): refinement recovers the
       coefficients but not R, hence the covariance matrix of a fit.  X~ loses
       less.  In memory it costs a shifted copy of the numeric variables and one
       more cross-product, so it is formed only where X'X could lose about 2e-10
       (with a margin for the estimate of kappa). */
    if (!remote) {
	if (loss <= XTX_QR_CENTER) return rank;
	shifted = shift(&D, &T, &Gs);
    }
    kept(p, rank, pivot, in);
    for (int j = 0; j < p; j++) {
	if (!sure) in[j] = G[j * (p1 + 1)] > 0;
	if (in[j]) {
            cols[k++] = j + 1;
            /* A retained slope can be constant within its level. A
               shift to zero would leave split() with no norm. */
            if (shifted && !(Gs[j * (p1 + 1)] > 0)) shifted = 0;
        }
    }
    if (shifted && !apart(p, T, in)) shifted = 0;
    /* In memory, once X'X needs correction, an unavailable shift must
       lead to the row passes. Otherwise the accuracy of the factor would
       depend on whether we can represent the change of basis. Remote
       scans retain their separate cost policy. */
    if (remote && !shifted && loss <= XTX_QR_AGAIN) return rank;

    if (!remote && !shifted && unpivoted && easy_columns(p, G, R)) return rank;

    /* The passes recover the factor of the hard columns. When X'X
       could not tell the rank, apply lm()'s rule to the result. */
    size_t k1 = k;
    double *S = (double *) xtx_alloc(k1 * k + 1, sizeof(double)), *A = (double *) xtx_alloc(k1 * k + 1, sizeof(double));
    double *B = (double *) xtx_alloc(k1 * k + 1, sizeof(double));
    for (int j = 0; j < k; j++)
	for (int i = 0; i < k; i++) S[i + j * k1] = (shifted ? Gs : G)[cols[i] - 1 + (cols[j] - 1) * p1];
    int enough = 0;
    if (shifted && sure) {
	memcpy(A, S, sizeof(double) * k1 * k);
	enough = chol_upper(k, A) && kappa2(k, k, A) <= XTX_QR_AGAIN;
    }
    if (!enough) {
	/* A is overwritten after the passes and S is dead after split.
	   Use them for the basis and its products, each at most k by k. */
	double *W = A, *P = S;
	int *order = (int *) xtx_alloc(k1 + 1, sizeof(int));
	void *mark = xtx_mark();
	int h = split(k, S, B, order, W), again = h;
	xtx_release(mark);
	if (!h && sure && !shifted) return rank;
	for (int i = 0; i < XTX_QR_PASSES && again > 0; i++) {
	    products(&D, shifted, k, cols, h, W, P);
	    again = pass(k, h, tol, order, P, W, B);
	    xtx_release(mark);
	}
	if (again < 0) return XTX_QR_NO_FACTOR;
	for (int j = 0; j < k; j++) memcpy(A + (order[j] - 1) * k1, B + j * k1, sizeof(double) * k1);
    }
    if (shifted) {
	memcpy(B, A, sizeof(double) * k1 * k);
	unshift(k, k, cols, p, T, B);
    } else B = A;
    if (!enough) {
	rank = rule(k, k, p, cols, n, sure ? 0 : tol, B, pivot);
	kept(p, rank, pivot, in);
	if (shifted) { /* the factor of the columns kept of X~ */
	    int m = 0, *order = (int *) xtx_alloc(p1 + 1, sizeof(int));
	    for (int j = 0; j < k; j++)
		if (in[cols[j] - 1]) memmove(A + m++ * k1, A + j * k1, sizeof(double) * k1);
	    rule(k, m, m, NULL, n, 0, A, order);
	}
    }
    memset(R, 0, sizeof(double) * p1 * p);
    for (int j = 0; j < p; j++) {
	double *r = R + j * p1;
	for (int i = 0; i < rank; i++) r[i] = j < rank ? B[i + j * k1] : G[pivot[i] - 1 + (pivot[j] - 1) * p1];
	if (j >= rank) solve_trans(rank, p, R, r);
    }
    *centered = shifted && apart(p, T, in);
    if (*centered)
	for (int j = 0; j < rank; j++) memcpy(Rt + j * p1, A + j * k1, sizeof(double) * (size_t) rank);
    return rank;
}

void xtx_qr_solve(xtx_qr_ask *ask, void *host, int k, int m, const double *R, const double *G, int shifted,
		  const double *h, double *b)
{
    size_t k1 = k, size = k1 * m;
    if (!k) return;
    memcpy(b, h, sizeof(double) * size);
    solve_columns(k, m, R, b);
    /* The normal equations lose about kappa^2 * eps of accuracy.  When that is
       already at the level of rounding, refinement cannot help.  In memory, the
       coefficients of a shifted design are always refined: its factor does not
       tell that Y, far from zero as the columns of X were, loses accuracy in
       X~'Y (coefficients measured 3 to 20 times less accurate without it,
       against exact sums; one more pass, ~1% of qr() and coef()).  A remote
       design is refined from the moments already summed, without another scan,
       unless it is so badly conditioned (columns nearly collinear, or far from
       zero and not shifted) that they have lost the digits: each step is then a
       scan.  A step multiplies the error by about its first relative size, so
       that after a correction below sqrt(eps) the next would be at the level of
       rounding. */
    double kappa = kappa2(k, k, R), last = INFINITY;
    if (kappa <= XTX_QR_REFINE && (G || !shifted)) return;
    double *B = (double *) xtx_alloc(size + 1, sizeof(double)), *r = (double *) xtx_alloc(size + 1, sizeof(double));
    for (int i = 0; i < XTX_QR_STEPS && last > (G ? sqrt(DBL_EPSILON) : 0); i++) {
	/* (a response with missing values has no coefficients, and keeps them) */
	for (size_t a = 0; a < size; a++) B[a] = isfinite(b[a]) ? b[a] : 0;
	if (G && kappa <= XTX_QR_CENTER) {
	    memcpy(r, h, sizeof(double) * size);
	    xtx_dgemm("N", "N", k, m, k, -1, G, k, B, k, 1, r, k);
	} else {
	    ask(host, "residual", m, B, r, size);
	}
	solve_columns(k, m, R, r);
	last = update(k, m, b, r, last);
    }
}
