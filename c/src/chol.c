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

/* The mean as R's mean() computes it, in two passes. */
static long double center_mean(xtx_len n, const double *x)
{
    long double s = 0.0, t = 0.0;
    for (xtx_len i = 0; i < n; i++) s += x[i];
    s /= n;
    if (!isfinite((double) s)) return s;
    for (xtx_len i = 0; i < n; i++) t += x[i] - s;
    return s + t / n;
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

/* Norms from X'X near the limits of double precision lose the column's
   scale. Only in-memory designs can switch to a dense factorization.
   Columns clearly above tolerance are judged from G alone. A wide,
   full-rank design can use blocked LAPACK with an extra margin above
   the recheck band for differences in rounding. */
int xtx_qr_plan(xtx_len p, double n, const double *diag, double tol, double minabs,
                int remote, double *hi, double *dres, double *lower)
{
    double susp = fmax(1e-8, 100 * (tol * tol));
    int blocked = p >= 128 && n >= p;
    for (xtx_len j = 0; j < p; j++) {
        double d = diag[j];
        if (!remote && (d > 1e280 || (d > 0 && d < 1e-280))) return 0;
        if (!(d > 0)) blocked = 0;
        hi[j] = susp * d;
        /* A zero diagonal needs no recheck if underflow is ruled out. */
        dres[j] = d == 0 && minabs * minabs > 1e-300 ? 0 : NAN;
    }
    if (!blocked) return 1;
    double margin = sqrt(2 * susp);
    for (xtx_len j = 0; j < p; j++) lower[j] = margin * sqrt(diag[j]);
    return 2;
}

int xtx_qr_recheck(xtx_len k, const double *diag, const double *res, const double *norm,
                   double tol, double *dres, int *taken)
{
    for (xtx_len j = 0; j < k; j++) {
        if (norm[j] > 0 && !(diag[j] > 0)) return 0;
        double ratio = norm[j] > 0 ? res[j] / norm[j] : 0;
        dres[j] = ratio * ratio * diag[j];
        /* dqrdc2 keeps a tie, but a zero residual never adds rank. */
        taken[j] = ratio > 0 && ratio >= tol;
    }
    return 1;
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

/* Pivoted Cholesky factor of a symmetric p x p matrix G with the limited
   column pivoting of LINPACK's dqrdc2 (as in qr() and lm()): columns are
   taken in order, and a column that fails the rule below is moved to the
   end, after the columns already moved.  As in dqrdc2, columns are tested
   only until `lup` columns are taken; the rest stay in place.

   Rule: column j, whose squared residual norm after projection on the
   columns already taken is d, is taken when scale[j] > 0 and
   d > tol * scale[j] (ties = 0) or d >= tol * scale[j] (ties = 1).  The
   callers (xtx_pivchol() in R, the QR of a design in Python):
   * qr() (xtx_qr_chol()): G = X'X, scale = diag(G), tol = tol^2 of qr(),
     ties = 1 (dqrdc2 keeps a column whose residual norm equals tol times
     its norm);
   * fixed effects (xf_fe_pivchol() of xtx.fit): G = X'MX (the FE absorbed), scale the
     variances before absorption, tol = collin.tol, ties = 0 (fixest).

   Suspect band (lo, hi: p values each, or length 0 for none): from G, d is
   accurate only to rounding, so a column with lo[j] <= d <= hi[j] cannot be
   judged from G.  Unless `dres[j]` (its squared residual norm, computed
   from the data by the caller) is given, such a column is provisionally
   moved and listed in the result for the caller to check.  With dres[j],
   d = dres[j] and the column is taken when scale[j] > 0, d > 0 and the rule
   holds, with R[j, j] = sqrt(d).  (qr() passes lo = -Inf and
   hi = susp * G[j, j], susp >= 100 tol^2, so that every column taken from
   G is clearly above tol, and a zero norm in G, which can be underflow, is
   always a suspect; FE passes a narrow band around tol * scale[j].)

   Output: R (p x p, column-major) is upper triangular in pivoted order, with
   zeros below the diagonal and in the block of the moved columns' residuals;
   pivot (p values) and suspects (*nsus values) are 1-based; the return value
   is the rank.  Scratch memory comes from xtx_alloc(). */
int xtx_core_chol_pivot(int p, const double *G, const double *scale, double tol, int ties,
		       const double *lo, const double *hi, int lup, const double *dres,
		       double *R, int *pivot, int *suspects, int *nsus)
{
    int band = lo != NULL && hi != NULL;
    if (lup < 0 || lup > p) lup = p;
    int p1 = p > 0 ? p : 1;
    int *acc = (int *) xtx_alloc(p1, sizeof(int));
    int *rej = (int *) xtx_alloc(p1, sizeof(int));
    int *sus = suspects;
    int *rest = (int *) xtx_alloc(p1, sizeof(int));
    double *Rw = (double *) xtx_alloc((size_t) p * p1, sizeof(double));
    double *x = (double *) xtx_alloc(p1, sizeof(double));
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
	double ss = 0.0;
	for (int a = 0; a < k; a++) {
	    double s = G[acc[a] + (xtx_len) j * p];
	    const double *ra = Rw + (size_t) a * p;
	    for (int b = 0; b < a; b++) s -= ra[b] * x[b];
	    x[a] = s / ra[a];
	    ss += x[a] * x[a];
	}
	double d = gjj - ss;
	double thr = tol * scale[j];
	int take;
	if (!isnan(dres[j])) {
	    /* judged from the data by the caller (a zero residual never
	       counts) */
	    d = dres[j];
	    take = scale[j] > 0.0 && d > 0.0 && isfinite(d) && (ties ? d >= thr : d > thr);
	} else if (band && lo[j] <= d && d <= hi[j]) {
	    /* within rounding of the rule: the caller checks it against the
	       data */
	    take = 0;
	    sus[ns++] = j;
	} else {
	    take = scale[j] > 0.0 && isfinite(d) && (ties ? d >= thr : d > thr);
	}
	if (take) {
	    double *rk = Rw + (size_t) k * p;
	    for (int a = 0; a < k; a++) rk[a] = x[a];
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
	for (int a = 0; a < k; a++) {
	    double s = G[acc[a] + (xtx_len) j * p];
	    const double *ra = Rw + (size_t) a * p;
	    for (int b = 0; b < a; b++) s -= ra[b] * col[b];
	    col[a] = s / ra[a];
	}
    }
    for (int q = 0; q < ns; q++) suspects[q]++;
    *nsus = ns;
    return k;
}
