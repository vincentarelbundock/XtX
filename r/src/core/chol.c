/*
 *  XtX core: pivoted Cholesky factorization (Kata w0a0; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <math.h>
#include <string.h>
#include "xtx_core.h"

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

    for (int j = 0; j < p; j++) {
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

    memset(R, 0, sizeof(double) * (size_t) p * p);
    for (int a = 0; a < k; a++)
	for (int b = 0; b <= a; b++)
	    R[b + (xtx_len) a * p] = Rw[b + (size_t) a * p];
    /* columns not taken, in pivoted order (untested, then moved):
       R12 = R11^-T G[acc, j] */
    for (int a = 0; a < k; a++) pivot[a] = acc[a] + 1;
    for (int q = 0; q < nrest; q++) pivot[k + q] = rest[q] + 1;
    for (int q = 0; q < nrej; q++) pivot[k + nrest + q] = rej[q] + 1;
    for (int q = k; q < p; q++) {
	int j = pivot[q] - 1;
	double *col = R + (xtx_len) q * p;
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
