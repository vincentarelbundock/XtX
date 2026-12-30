/*
 *  XtX core: pivoted Cholesky factorization (Kata w0a0; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <float.h>
#include <math.h>
#include <string.h>
#include "xtx_core.h"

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

int xtx_center_rows(xtx_len p)
{
    if (p <= 0 || p > 2000) return 0;
    return p < 50 ? 200 : 4 * (int) p;
}

/* The column of an interaction can contain both unit entries and a
   product of shifts near 1e14. Compare relative to that column's scale. */
static double center_scale(const double *x, xtx_len p)
{
    double scale = 1.;
    for (xtx_len i = 0; i < p; i++) {
        if (!isfinite(x[i])) return 0.;
        if (fabs(x[i]) > scale) scale = fabs(x[i]);
    }
    return scale;
}

int xtx_center_check(xtx_len m, xtx_len p, const double *product, const double *target,
                     const double *T, double *out)
{
    double scale = 1., residual = 0.;
    for (xtx_len i = 0; i < m * p; i++) {
        double d = fabs(product[i] - target[i]);
        if (!isfinite(d)) return 0;
        if (d > residual) residual = d;
        if (fabs(target[i]) > scale) scale = fabs(target[i]);
    }
    if (residual > 1e-8 * scale) return 0;
    for (xtx_len j = 0; j < p; j++) {
        double s = center_scale(T + j * p, p);
        if (!s) return 0;
        for (xtx_len i = 0; i < p; i++) {
            xtx_len k = i + j * p;
            if (i >= j && fabs(T[k] - (i == j)) > 1e-8 * s) return 0;
            out[k] = i >= j ? (i == j) : (fabs(T[k]) < 1e-10 * s ? 0. : T[k]);
        }
    }
    return 1;
}

/* Each off-diagonal coefficient is K[i,j] times the product of shifts
   present in j but absent from i. Skip zeros before forming products. */
int xtx_center_closed(xtx_len p, xtx_len nv, const double *K, const int *membership,
                      const double *shift, const double *T, double *out)
{
    for (xtx_len j = 0; j < p; j++) {
        double s = T ? center_scale(T + j * p, p) : 1.;
        if (!s) return 0;
        for (xtx_len i = 0; i < p; i++) {
            xtx_len k = i + j * p;
            double x = i == j;
            if (i < j && K[k] != 0.) {
                long double prod = 1.;
                for (xtx_len v = 0; v < nv; v++)
                    if (membership[j * nv + v] && !membership[i * nv + v]) prod *= shift[v];
                x = K[k] * (double) prod;
            }
            if (!isfinite(x) || (T && fabs(x - T[k]) > 1e-6 * s)) return 0;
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

/* Norms from X'X near the limits of double precision lose the column's
   scale. Only in-memory designs can switch to a dense factorization.
   Columns clearly above tolerance are judged from G alone. A wide,
   full-rank design can use blocked LAPACK with an extra margin above
   the recheck band for differences in rounding. */
int xtx_qr_plan(xtx_len p, double n, const double *diag, double tol, double minabs,
                int remote, double *dres, double *lower, double *kappa2)
{
    int blocked = p >= 128 && n >= p;
    for (xtx_len j = 0; j < p; j++) {
        double d = diag[j];
        if (!remote && (d > 1e280 || (d > 0 && d < 1e-280))) return 0;
        if (!(d > 0)) blocked = 0;
        /* A zero diagonal needs no recheck if underflow is ruled out. */
        dres[j] = d == 0 && minabs * minabs > 1e-300 ? 0 : NAN;
    }
    if (!blocked) return 1;
    double margin = sqrt(2 * suspect_band(tol));
    for (xtx_len j = 0; j < p; j++) lower[j] = margin * sqrt(diag[j]);
    /* With R's columns scaled to unit norm, judge_error() leaves no column in
       doubt when |R^-1|_1^2 < 1 / gram_error(), and |R^-1|_1 <= kappa. */
    *kappa2 = 1 / gram_error(n);
    return 2;
}

int xtx_qr_recheck(const double *diag, xtx_len k, const int *suspects, const double *res,
                   const double *norm, double tol)
{
    int out = 1;
    for (xtx_len i = 0; i < k; i++) {
        if (norm[i] > 0 && !(diag[suspects[i] - 1] > 0)) return 0;
        /* dqrdc2 keeps a tie, but a zero residual never adds rank. */
        double ratio = norm[i] > 0 ? res[i] / norm[i] : 0;
        if (ratio > 0 && ratio >= tol) out = 2;
    }
    return out;
}

int xtx_qr_settled(xtx_len k, const double *res, const double *norm, const double *step,
                   const double *last, double tol)
{
    int out = 1;
    for (xtx_len i = 0; i < k; i++) {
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

double xtx_qr_update(xtx_len p, xtx_len k, const double *b, const double *db,
                     double last, double *out)
{
    double delta = 0, scale = DBL_MIN;
    for (xtx_len j = 0; j < k; j++) {
        xtx_len start = j * p, end = start + p;
        double change = 0, peak = 0;
        for (xtx_len i = start; i < end; i++) {
            out[i] = b[i] + db[i];
            if (!isfinite(out[i])) {
                /* Discard this response's entire correction. */
                change = peak = 0;
                for (xtx_len h = start; h < end; h++) {
                    out[h] = b[h];
                    if (fabs(b[h]) > peak) peak = fabs(b[h]);
                }
                break;
            }
            if (fabs(out[i]) > peak) peak = fabs(out[i]);
            if (fabs(db[i]) > change) change = fabs(db[i]);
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

/* The rounding error of d = G[j, j] - x'x, where x = R11^-T G[acc, j]. With b
   = R11^-1 x the coefficients of column j on those taken, d = G[j, j] - 2
   b'G[acc, j] + b'G[acc, acc] b, whose terms have the size of (|x_j| + sum_a
   |b_a| |x_a|)^2. After two columns that differ by 1e-4 of their size, b is
   about 1e4, and rounding passes for a residual above suspect_band().
   b (k values): scratch. */
static double judge_error(int p, int k, double n, const double *G, int j, const int *acc,
			  const double *Rw, const double *x, double *b)
{
    double size = sqrt(G[j + (xtx_len) j * p]);
    memcpy(b, x, sizeof(double) * (size_t) k);
    solve_upper(k, p, Rw, b);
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
   and listed in the result for the caller to check, with xtx_qr_recheck(),
   but for one with dres[j] = 0, known to be zero (the others: NaN).

   Output: R (p x p, column-major) is upper triangular in pivoted order, with
   zeros below the diagonal and in the block of the moved columns' residuals;
   pivot (p values) and suspects (*nsus values) are 1-based; the return value
   is the rank.  Scratch memory comes from xtx_alloc(). */
int xtx_core_chol_pivot(int p, const double *G, double tol, double n, const double *dres,
		       double *R, int *pivot, int *suspects, int *nsus)
{
    double band = suspect_band(tol);
    int p1 = p > 0 ? p : 1, lup = n < p ? (int) n : p;
    int *acc = (int *) xtx_alloc(p1, sizeof(int));
    int *rej = (int *) xtx_alloc(p1, sizeof(int));
    int *sus = suspects;
    int *rest = (int *) xtx_alloc(p1, sizeof(int));
    double *Rw = (double *) xtx_alloc((size_t) p * p1, sizeof(double));
    double *x = (double *) xtx_alloc(p1, sizeof(double));
    double *coef = (double *) xtx_alloc(p1, sizeof(double));
    int k = 0, nrej = 0, ns = 0, nrest = 0;

    /* Both triangular solves can take cubic time. Poll between columns,
       outside the dot products. */
    for (int j = 0; j < p; j++) {
	if (xtx_check_interrupt && j % 8 == 0) xtx_check_interrupt();
	if (k >= lup) {
	    rest[nrest++] = j;
	    continue;
	}
	double gjj = G[j + (xtx_len) j * p];
	/* forward substitution: x = R11^-T G[acc, j] */
	for (int a = 0; a < k; a++) x[a] = G[acc[a] + (xtx_len) j * p];
	solve_trans(k, p, Rw, x);
	double d = gjj - dot(k, x, x);
	if (dres[j] == 0) {
	    rej[nrej++] = j;
	} else if (d <= band * gjj || d <= judge_error(p, k, n, G, j, acc, Rw, x, coef)) {
	    /* within rounding of the rule: the caller checks it against the
	       data */
	    sus[ns++] = j;
	    rej[nrej++] = j;
	} else if (gjj > 0.0 && isfinite(d)) { /* (the band is above the rule) */
	    double *rk = Rw + (size_t) k * p;
	    memcpy(rk, x, sizeof(double) * (size_t) k);
	    rk[k] = sqrt(d);
	    acc[k++] = j;
	} else {
	    rej[nrej++] = j;
	}
    }

    for (int a = 0; a < k; a++) {
	if (xtx_check_interrupt && a % 8 == 0) xtx_check_interrupt();
	double *col = R + (xtx_len) a * p;
	memcpy(col, Rw + (size_t) a * p, sizeof(double) * (a + 1));
	memset(col + a + 1, 0, sizeof(double) * (p - a - 1));
    }
    /* columns not taken, in pivoted order (untested, then moved):
       R12 = R11^-T G[acc, j] */
    for (int a = 0; a < k; a++) pivot[a] = acc[a] + 1;
    for (int q = 0; q < nrest; q++) pivot[k + q] = rest[q] + 1;
    for (int q = 0; q < nrej; q++) pivot[k + nrest + q] = rej[q] + 1;
    for (int q = k; q < p; q++) {
	if (xtx_check_interrupt && q % 8 == 0) xtx_check_interrupt();
	int j = pivot[q] - 1;
	double *col = R + (xtx_len) q * p;
	memset(col + k, 0, sizeof(double) * (p - k));
	for (int a = 0; a < k; a++) col[a] = G[acc[a] + (xtx_len) j * p];
	solve_trans(k, p, Rw, col);
    }
    for (int q = 0; q < ns; q++) suspects[q]++;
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
   the order easy, hard (xtx_qr_split()); X'X gives the factor E'E of the easy
   ones, whatever their number (the indicators of a factor), and

       X_easy = Q E,   X_hard = Q F + Z T,   R = [E F; 0 T],

   where each pass measures Z = X W in the data, W the last columns of R^-1,
   and takes from it what X'X had lost: Q'Z, which should be 0, and Z'Z, which
   should be I (xtx_qr_pass()).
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

int xtx_qr_split(int k, const double *G, double *R, int *order, double *W)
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

int xtx_qr_pass(int k, int h, double tol, const int *order, const double *P, double *W, double *R)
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
int xtx_qr_rule(int k, int m, int p, const int *cols, double n, double tol, double *A, int *pivot)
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
