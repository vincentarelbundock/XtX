"""The QR factorization of a design (a port of r/R/qr.R).

``qr(D)`` factors a design as R's ``qr()`` does for an ``xtx_matrix``: not
by Householder reflections on the dense matrix, but from X'X, which the
structured kernels give without forming X. The columns kept and their order
are those of ``lm()`` (the limited pivoting of LINPACK's ``dqrdc2``, as a
pivoted Cholesky factorization of X'X in the C core shared with R); columns
too close to the threshold to be judged from X'X are checked against the
data. The coefficients are refined from the residuals, which recovers the
accuracy the normal equations lose. A badly conditioned design has its
columns centered for the factor (as in R, see :func:`_center`).

Pivots are 0-based here (as in ``scipy.linalg.qr(pivoting=True)``); R's are
1-based.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.linalg import lapack, solve_triangular

from . import _core, _ops
from ._design import Design, _as_float_matrix, design_finite, design_matrix

__all__ = ["DesignQR", "qr"]


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------


def _bs(R11: np.ndarray, rhs: np.ndarray, trans: bool = False) -> np.ndarray:
    """Solve R11 b = rhs (or R11' b = rhs), also at rank 0."""
    if R11.shape[0] == 0:
        return np.zeros((0, rhs.shape[1]))
    return solve_triangular(R11, rhs, lower=False, trans="T" if trans else "N", check_finite=False)


def _solve_normal(R11: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve R11' R11 b = rhs."""
    return _bs(R11, _bs(R11, rhs, True))


def _kappa2(R11: np.ndarray) -> float:
    """kappa^2 of the columns of a triangular factor scaled to unit norm
    (an estimate, from the reciprocal condition number)."""
    k = R11.shape[1]
    nrm = np.sqrt(np.sum(R11**2, axis=0))
    if not np.all(nrm > 0):
        return np.inf
    rc, info = lapack.dtrcon(np.asfortranarray(R11 / nrm), norm="1", uplo="U")
    return np.inf if (info != 0 or rc <= 0) else (1.0 / rc) ** 2


def _col_norms(M: np.ndarray) -> np.ndarray:
    """Euclidean norms of the columns, scaled so that neither the squares
    overflow nor underflow."""
    if M.shape[1] == 0:
        return np.zeros(0)
    mx = np.max(np.abs(M), axis=0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        s = np.where(mx > 0, mx, 1.0)
        out = mx * np.sqrt(np.sum((M / s) ** 2, axis=0))
    return np.where(mx > 0, out, 0.0)


def _min_nonzero(x: Design) -> float:
    """The smallest absolute value of a non-zero entry (inf: none)."""
    out = np.inf
    for _, _, X in _ops.dense_chunks(x):
        a = np.abs(X)
        a = a[a > 0]
        if a.size:
            out = min(out, float(a.min()))
    return out


# ----------------------------------------------------------------------
# The pivoted Cholesky factor of X'X
# ----------------------------------------------------------------------


def _pivoted_chol(G, scale, tol, ties, band, recheck, lup, dres):
    """The factor of G with lm()'s rule (the C core's loop); suspects
    (columns within `band` of the rule) are judged by recheck(R, rank,
    pivot, cols) -> (dres, taken), and the factorization repeated until
    each was judged against the columns actually taken before it. Returns
    (R, rank, pivot) (pivot 0-based), or None when recheck gave up."""
    p = G.shape[0]
    lo, hi = (None, None) if band is None else band
    dres = np.array(dres, dtype=np.float64)
    while True:
        R, rank, pv, sus = _core.chol_pivot(G, scale, tol, ties, lo, hi, lup, dres)
        sus = sus.astype(np.intp) - 1
        new = sus[np.isnan(dres[sus])]
        if new.size == 0:
            return R, rank, pv.astype(np.intp) - 1
        v = recheck(R, rank, pv.astype(np.intp) - 1, new)
        if v is None:
            return None
        dres[new] = v[0]
        taken = new[v[1]]
        if taken.size == 0:
            return R, rank, pv.astype(np.intp) - 1
        # a suspect turned out to be independent: every later column,
        # suspects included, was judged without it
        dres[np.arange(p) > taken.min()] = np.nan


def _resid2(x, G, R, rank, pivot, cols):
    """For the columns `cols` of x: the norm of the residual after
    projection on the columns taken before each of them, relative to the
    column's norm, both computed from the data (one refinement step), and
    whether the column has a non-zero entry. In blocks of columns."""
    acc = pivot[:rank]
    p = G.shape[0]
    dg = np.diag(G)
    ratio = np.zeros(len(cols))
    nonzero = np.zeros(len(cols), dtype=bool)
    for b0 in range(0, len(cols), 32):
        blk = np.arange(b0, min(b0 + 32, len(cols)))
        k = len(blk)
        M = np.zeros((p, k), order="F")
        E = np.zeros((p, k), order="F")
        A = []
        for u in range(k):
            j = cols[blk[u]]
            a = int(np.sum(acc < j))
            Au = acc[:a]
            A.append(Au)
            Ra = R[:a, :a]
            cf = _solve_normal(Ra, G[Au, j].reshape(-1, 1))[:, 0]
            M[j, u] = 1.0
            M[Au, u] = -cf
            E[j, u] = 1.0
        res = x @ M
        h = x.T @ res
        for u in range(k):
            a = len(A[u])
            Ra = R[:a, :a]
            M[A[u], u] -= _solve_normal(Ra, h[A[u], u].reshape(-1, 1))[:, 0]
        # a column's norm is sqrt(G[j, j]), accurate to rounding, unless
        # G[j, j] is zero (possibly underflow): then it comes from the data
        dz = dg[cols[blk]] == 0
        nrm = _col_norms(x @ np.asfortranarray(np.column_stack([M, E[:, dz]])))
        res_n = nrm[:k]
        col_n = np.sqrt(dg[cols[blk]])
        col_n[dz] = nrm[k:]
        nonzero[blk] = col_n > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio[blk] = np.where(col_n > 0, res_n / np.where(col_n > 0, col_n, 1.0), 0.0)
    return ratio, nonzero


def _chol(x, G, tol):
    """Pivoted Cholesky factor of G = X'X with lm()'s rule. Columns whose
    residual norm is too small to judge from G, or whose norm in G is
    zero, are suspects: their residual norms are computed from the data.
    Returns (R, rank, pivot), or None when a column with a zero norm in G
    is not zero in the data (its square underflowed)."""
    p = G.shape[0]
    # columns taken from G alone are clearly above tol
    susp = max(1e-8, 100 * tol**2)
    dg = np.diag(G).copy()
    # On a wide, full-rank design the limited pivot keeps every column in
    # order, and a blocked LAPACK factorization is much faster. Leave a
    # margin above the recheck band for rounding differences.
    if p >= 128 and x.n >= p and np.all(dg > 0):
        try:
            Rw = np.linalg.cholesky(G).T
        except np.linalg.LinAlgError:
            Rw = None
        if Rw is not None and np.all(np.isfinite(np.diag(Rw))) and \
                np.all(np.diag(Rw) > np.sqrt(2 * susp) * np.sqrt(dg)):
            return np.ascontiguousarray(Rw), p, np.arange(p)
    dres = np.full(p, np.nan)
    # A zero norm in G is a zero column unless the column's non-zero
    # entries can be so small that their squares underflow: when the
    # design's smallest possible non-zero entry rules that out, zero
    # columns need no check against the data.
    if np.any(dg == 0) and _min_nonzero(x) ** 2 > 1e-300:
        dres[dg == 0] = 0.0

    def recheck(R, rank, pivot, new):
        ratio, nonzero = _resid2(x, G, R, rank, pivot, new)
        if np.any(nonzero & ~(dg[new] > 0)):
            return None
        # the kernel takes a column when dres >= tol^2 * G[j, j], that is,
        # when its residual norm is at least tol times its norm (as
        # dqrdc2, a tie with tol keeps the column)
        return (np.where(nonzero, ratio**2 * dg[new], 0.0), nonzero & (ratio > 0) & (ratio >= tol))

    return _pivoted_chol(G, dg, tol**2, True, (np.full(p, -np.inf), susp * dg), recheck,
                         min(x.n, p), dres)


# ----------------------------------------------------------------------
# Centering of a badly conditioned design
# ----------------------------------------------------------------------


class _Columns:
    """A dense design with its columns shifted, X~ = X T with T = I - e_0 c'
    (unit upper triangular): X~[:, j] = X[:, j] - c[j] X[:, 0] for the
    design of a model with an intercept first. Products are formed chunk by
    chunk from the shifted values, never as X B - c'B (which would cancel)."""

    def __init__(self, x: Design, c: np.ndarray):
        self.s = x._scale
        self.base = x._unscaled() if self.s is not None else x
        self.c = c

    def chunks(self):
        for i0, i1, X in _ops.dense_chunks(self.base):
            Xc = X - self.c
            if self.s is not None:
                Xc = Xc * self.s[i0:i1, None]
            yield i0, i1, Xc

    def mult(self, B):
        out = np.empty((self.base.n, B.shape[1]))
        for i0, i1, Xc in self.chunks():
            out[i0:i1] = Xc @ B
        return out

    def xty(self, Y):
        out = np.zeros((self.base.p, Y.shape[1]))
        for i0, i1, Xc in self.chunks():
            out += Xc.T @ Y[i0:i1]
        return out


def _map_components(base: Design, f) -> Design:
    """The design of the structure of `base` with each component replaced by f(component)."""
    S = base._structure
    return Design(structure=replace(S, terms=[replace(t, components=[f(c) for c in t.components]) for t in S.terms]))


def _shifted_variables(base: Design) -> dict:
    """The numeric variables (one column) of a structured design whose mean
    is large compared with their spread, with that mean: {variable: mean}."""
    vals = {}
    for t in base._structure.terms:
        for c in t.components:
            if c.kind == "n" and c.values.shape[1] == 1 and c.var not in vals:
                vals[c.var] = c.values[:, 0]
    shift = {}
    for v, a in vals.items():
        if a.size < 2:
            continue
        mu = float(np.mean(a))
        sd = float(np.std(a, ddof=1))
        if not np.isfinite(sd):
            sd = 0.0
        if np.isfinite(mu) and abs(mu) > sd:
            shift[v] = mu
    return shift


def _shift_matrix(base: Design, shift: dict):
    """T with X(shifted) = X T, T unit upper triangular, for the shift of
    numeric variables of a structured design, or None. As R does
    (xtx_center_shift()): T is found on prototype rows, whose numeric
    variables are drawn near zero (which keeps the prototype design well
    conditioned) and factors at random, and then rebuilt in closed form
    (xtx_center_exact()): the column of a term with shifted variables A is
    the product of (v_a - s_a) over A, so its entry on a column of a term
    with variables B is a constant (-1, 0 or 1: T at unit shifts, rounded)
    times the product of the s_a, a in A but not in B. Closed form
    matters when shifts are large (x and z near 1e7: an entry of the column
    of x:z is near 1e14, and the least squares solve finds the entries
    of a column to 1e-16 of its largest only)."""
    p = base.p
    n = base.n
    if p > 2000 or n == 0:
        return None
    rng = np.random.default_rng(20261209)
    m = max(4 * p, 200)
    P = base._rows(rng.integers(0, n, m))
    codes: dict = {}
    nums: dict = {}
    for t in P._structure.terms:
        for c in t.components:
            if c.kind == "f" and c.var not in codes:
                codes[c.var] = rng.integers(1, c.nrc + 1, m).astype(np.int32)
            elif c.kind == "n" and c.values.shape[1] == 1 and c.var not in nums:
                nums[c.var] = rng.standard_normal(m)

    def build(sh):
        def rep(c):
            if c.kind == "f":
                return replace(c, codes=codes[c.var])
            if c.values.shape[1] == 1:
                return replace(c, values=np.asfortranarray((nums[c.var] - sh.get(c.var, 0.0)).reshape(-1, 1)))
            return c
        return _map_components(P, rep).to_numpy()

    X0 = build({})
    X1 = build(shift)
    X1u = build({v: 1.0 for v in shift})
    if np.linalg.matrix_rank(X0) < p:
        return None
    Tm = np.linalg.lstsq(X0, X1, rcond=None)[0]
    if not np.all(np.isfinite(Tm)) or np.max(np.abs(X0 @ Tm - X1)) > 1e-8 * max(1.0, np.max(np.abs(X1))):
        return None
    ts = np.maximum(1.0, np.max(np.abs(Tm), axis=0))[None, :] * np.ones((p, 1))
    low = np.tril_indices(p, -1)
    if np.any(np.abs(np.diag(Tm) - 1) > 1e-8 * np.diag(ts)) or np.any(np.abs(Tm[low]) > 1e-8 * ts[low]):
        return None
    Tm[low] = 0.0
    Tm[np.abs(Tm) < 1e-10 * ts] = 0.0
    np.fill_diagonal(Tm, 1.0)
    # the closed form: the shifted variables of each term and the term of each column
    tv = [frozenset(c.var for c in t.components if c.var in shift) for t in base._structure.terms]
    col_term = np.concatenate([np.full(t.count, i) for i, t in enumerate(base._structure.terms)])
    K = np.round(np.linalg.lstsq(X0, X1u, rcond=None)[0])
    nt = len(tv)
    Su = np.ones((nt, nt))
    for i in range(nt):
        for j in range(nt):
            Su[i, j] = np.prod([shift[v] for v in tv[j] - tv[i]])
    Tx = K * Su[np.ix_(col_term, col_term)]
    Tx[low] = 0.0
    np.fill_diagonal(Tx, 1.0)
    if not np.all(np.isfinite(Tx)) or np.any(np.abs(Tx - Tm) > 1e-6 * ts):
        return Tm
    return Tx


def _centering(x: Design):
    """The design X~ = X T with its numeric variables shifted, and T: for a
    structured design, the variables whose mean is large compared with
    their spread are shifted, as in R (None when there are none, or no such
    T exists); for a dense design (no variables), every column but the
    intercept (the first, all ones) is shifted by its weighted mean, an
    exact transform whatever the shift. Returns (T, mult, xty, G) with the
    products of X~ and its cross-product."""
    base = x._unscaled() if x._scale is not None else x
    p = x.p
    if base._structure is not None:
        shift = _shifted_variables(base)
        if not shift:
            return None
        T = _shift_matrix(base, shift)
        if T is None:
            return None
        Dsh = _map_components(base, lambda c: replace(c, values=np.asfortranarray(c.values - shift[c.var]))
                              if c.kind == "n" and c.values.shape[1] == 1 and c.var in shift else c)
        if x._scale is not None:
            Dsh = Dsh._scaled(x._scale)
        Gs = np.asarray(Dsh.crossprod(), dtype=np.float64)
        return T, (lambda B: Dsh @ B), (lambda Y: Dsh.T @ Y), Gs
    w = None if x._scale is None else x._scale**2
    c = base.sum(weights=w) / (x.n if w is None else w.sum())
    if not np.all(np.isfinite(c)):
        return None
    c[0] = 0.0
    ctr = _Columns(x, c)
    Gs = np.zeros((p, p))
    for i0, i1, X in _ops.dense_chunks(base):
        if not np.all(X[:, 0] == 1.0):
            return None
        Xc = X - c
        if x._scale is not None:
            Xc = Xc * x._scale[i0:i1, None]
        Gs += Xc.T @ Xc
    T = np.eye(p)
    T[0, 1:] = -c[1:]
    return T, ctr.mult, ctr.xty, Gs


def _center(x: Design, G: np.ndarray, R: np.ndarray, rank: int, pivot: np.ndarray):
    """In memory, the factor of a badly conditioned X'X takes the values of
    the centered design, as in R: the columns kept and their order still
    come from the uncentered X'X, as in lm(). The normal equations lose
    about kappa^2 * eps (kappa: the condition number of X with columns
    scaled to unit norm, see DesignQR._coef()): refinement recovers the
    coefficients but not R, hence the covariance matrix of a fit. Centering
    costs a shifted copy of the numeric variables and one more
    cross-product, so it is done only when kappa^2 > 1e6, where that loss
    could exceed about 2e-10 (with a margin for the estimate of kappa).
    Returns (R, centered) with the factor of the shifted design in R, or
    None."""
    k = rank
    if k < 2 or not (_kappa2(R[:k, :k]) > 1e6):
        return None
    keep = pivot[:k]
    al = pivot[k:]
    ctr = _centering(x)
    if ctr is None:
        return None
    T, mult, xty, Gs = ctr
    if not np.all(np.isfinite(Gs)):
        return None
    # a kept column of X~ that uses an aliased column of X
    if len(al) and np.any(T[np.ix_(al, keep)] != 0):
        return None
    # (the kept columns are in increasing order, so that T[keep, keep] is
    # upper triangular and Rt T^-1 a triangular factor)
    Tk = T[np.ix_(keep, keep)]
    try:
        Rt = np.linalg.cholesky(Gs[np.ix_(keep, keep)]).T
    except np.linalg.LinAlgError:
        return None
    R11 = Rt @ solve_triangular(Tk, np.eye(k), lower=False)
    out = R.copy()
    out[:k, :k] = R11
    if len(al):
        out[:k, k:] = _bs(R11, G[np.ix_(keep, al)], True)
    return out, {"T": Tk, "Rt": Rt, "mult": mult, "xty": xty}


# ----------------------------------------------------------------------
# The factorization
# ----------------------------------------------------------------------


def _refine(mult, xty, R11, keep, b, Y, p, steps=3):
    """Iterative refinement of b, the solution of R11'R11 b = X'Y for the
    columns `keep` of a design (R11 their factor; mult and xty the design's
    products). Stops once the correction is at the level of rounding, or
    stops shrinking. A response whose residual or correction is not finite
    (entries near the largest double) keeps its last finite coefficients."""
    last = np.inf
    eps = np.finfo(float).eps
    for _ in range(steps):
        full = np.zeros((p, b.shape[1]))
        full[keep] = b
        with np.errstate(over="ignore", invalid="ignore"):
            r = xty(Y - mult(full))
            db = _solve_normal(R11, r[keep])
            nb = b + db
        bad = ~np.all(np.isfinite(nb), axis=0)
        if np.all(bad):
            break
        db[:, bad] = 0.0
        nb[:, bad] = b[:, bad]
        b = nb
        size = np.max(np.abs(db)) / max(np.max(np.abs(b)), np.finfo(float).tiny)
        if not (size > 64 * eps) or size > 0.25 * last:
            break
        last = size
    return b


class DesignQR:
    """The QR factorization of a design, made by :func:`qr`.

    ``rank`` and ``pivot`` (0-based; the first ``rank`` entries are the
    columns kept, in increasing order) are those of ``lm()``. The methods
    take responses ``y`` of one or several columns; the design is never
    formed for the products.
    """

    def __init__(self, design: Design, x: Design, R: np.ndarray, rank: int, pivot: np.ndarray,
                 tol: float, colexp: np.ndarray | None = None, centered: dict | None = None):
        self.design = design
        # the design the products use: a copy of dense storage the caller can change, with its
        # columns scaled by 2^-colexp in the rare dense fallback
        self._x = x
        self._R = R
        self.rank = int(rank)
        self.pivot = pivot
        self.tol = tol
        self._e = colexp
        self._centered = centered

    def __repr__(self) -> str:
        return f"<XtX.DesignQR: {self.design.n} x {self.design.p} design, rank {self.rank}>"

    # ---- pieces -------------------------------------------------------

    def _R11(self) -> np.ndarray:
        k = self.rank
        return np.ascontiguousarray(self._R[:k, :k])

    def _keep(self) -> np.ndarray:
        return self.pivot[: self.rank]

    def _full(self, b: np.ndarray, fill: float = 0.0) -> np.ndarray:
        out = np.full((self.design.p, b.shape[1]), fill)
        out[self._keep()] = b
        return out

    def _y(self, y: Any, rows: int | None = None):
        Y, vec = _as_float_matrix(y, self.design.n if rows is None else rows, "y")
        if _core.in_range(Y.T, 1e-120, 1e120):
            return Y, vec, None
        if not _core.all_finite(Y.T):
            raise ValueError("`y` must be finite.")
        # X'Y can overflow or underflow even when X'X and the answer fit.
        # Split each response into disjoint bands before scaling by powers
        # of two, so a large observation never erases a tiny one. Each
        # operation is linear in Y. The scaled entries lie within [1e-120, 1e120] in magnitude.
        parts, bands = [], []
        for j, col in enumerate(Y.T):
            mag = np.abs(col)
            exp = np.where(mag > 1e120, 720, np.where((mag < 1e-120) & (mag > 0), -720, 0))
            for e in np.unique(exp):
                if e == 0 and np.any(exp) and not np.any((exp == 0) & (mag > 0)):
                    continue
                parts.append(np.ldexp(np.where(exp == e, col, 0.), -e))
                bands.append((j, e))
        return np.stack(parts).T, vec, bands

    @staticmethod
    def _out(a: np.ndarray, vec: bool, bands, col_exp=None) -> np.ndarray:
        # Combine design and response exponents before ldexp: undoing one
        # first could overflow even when the coefficient is representable.
        if bands is not None:
            out = np.zeros((len(a), bands[-1][0] + 1))
            for col, (j, e) in zip(a.T, bands):
                out[:, j] += np.ldexp(col, e if col_exp is None else e - col_exp)
            a = out
        elif col_exp is not None:
            a = np.ldexp(a, -col_exp[:, None])
        return a[:, 0] if vec else a

    def _coef(self, Y: np.ndarray, steps: int = 3) -> np.ndarray:
        """Least squares coefficients of the first `rank` pivoted columns
        (in the scaled columns of the dense fallback), refined on the
        residuals. Each step costs one product and one crossproduct with
        the design. Refinement stops once the correction is at the level of
        rounding, or stops shrinking, and after at most `steps` steps."""
        k = self.rank
        x = self._x
        keep = self._keep()
        if k == 0:
            return np.zeros((0, Y.shape[1]))
        cc = self._centered
        if cc is not None:
            # X~'Y on the shifted design, solved with its well-conditioned
            # factor, refined and mapped back (beta = T beta~). Refined
            # always: the factor does not tell that Y, far from zero as the
            # columns of X were, loses accuracy in X~'Y (coefficients
            # measured 3 to 20 times less accurate without it, against exact
            # sums; one more pass, ~1% of qr() + coef), as in R.
            ht = cc["xty"](Y)[keep]
            bt = _solve_normal(cc["Rt"], ht)
            bt = _refine(cc["mult"], cc["xty"], cc["Rt"], keep, bt, Y, x.p, steps)
            return cc["T"] @ bt
        h = x.T @ Y
        R11 = self._R11()
        b = _solve_normal(R11, h[keep])
        # The normal equations lose about kappa^2 * eps of accuracy, where
        # kappa is the condition number of X with columns scaled to unit
        # norm (Cholesky is insensitive to column scaling). When that is
        # already at the level of rounding, refinement cannot help.
        if _kappa2(R11) > 64:
            b = _refine(lambda B: x @ B, lambda Z: x.T @ Z, R11, keep, b, Y, x.p, steps)
        return b

    def _fitted(self, Y: np.ndarray) -> np.ndarray:
        return self._x @ self._full(self._coef(Y))

    # ---- the methods (R: qr.coef, qr.fitted, ...) --------------------------

    def R(self) -> np.ndarray:
        """The p x p upper triangular factor, columns in pivoted order
        (R's ``qr.R()``)."""
        if self._e is not None:
            return np.ldexp(self._R, self._e[self.pivot])
        return self._R.copy()

    def coef(self, y: Any) -> np.ndarray:
        """Least squares coefficients of ``y``; NaN for the columns not kept
        (R: ``qr.coef()``, NA)."""
        Y, vec, bands = self._y(y)
        b = self._full(self._coef(Y), np.nan)
        return self._out(b, vec, bands, self._e)

    def fitted(self, y: Any) -> np.ndarray:
        """The fitted values (the projection of ``y`` on the kept columns)."""
        Y, vec, bands = self._y(y)
        return self._out(self._fitted(Y), vec, bands)

    def resid(self, y: Any) -> np.ndarray:
        """The residuals ``y - fitted(y)``."""
        Y, vec, bands = self._y(y)
        return self._out(Y - self._fitted(Y), vec, bands)

    def qty(self, y: Any) -> np.ndarray:
        """The first ``rank`` entries of Q'y."""
        Y, vec, bands = self._y(y)
        keep = self._keep()
        out = _bs(self._R11(), (self._x.T @ Y)[keep], True)
        return self._out(out, vec, bands)

    def qy(self, y: Any) -> np.ndarray:
        """Q y for ``y`` with ``rank`` rows (n values: Q is n x rank)."""
        Z, vec, bands = self._y(y, self.rank)
        return self._out(self._x @ self._full(_bs(self._R11(), Z)), vec, bands)

    def Q(self) -> np.ndarray:
        """The n x rank matrix Q (R's ``qr.Q()``; not the complete Q)."""
        return self._x @ self._full(_bs(self._R11(), np.eye(self.rank)))

    def solve(self, b: Any = None) -> np.ndarray:
        """The solution of X z = b (a square or full-rank design; R's
        ``solve()``); with no ``b``, the inverse of a square design.
        Coefficients outside the basis are zero."""
        n, p = self.design.n, self.design.p
        if self.rank != min(n, p):
            raise ValueError("singular matrix 'a' in solve")
        if b is None:
            if n != p:
                raise ValueError("only square matrices can be inverted")
            b = np.eye(n)
        res = self.coef(b)
        return np.where(np.isnan(res), 0.0, res)


def _snapshot(D: Design) -> Design:
    """D, with a copy of dense storage that may alias the caller's array:
    the factor and the later products then read the same values."""
    if D._dense is None or not D._shared:
        return D
    out = object.__new__(Design)
    out.__dict__.update(D.__dict__)
    out._dense = np.array(D._dense, order="F")
    out._shared = False
    out._cache = {}
    return out


def _factor(D: Design, tol: float, colexp: np.ndarray | None = None) -> DesignQR | None:
    """The factorization of D (None: its squares underflow)."""
    with np.errstate(all="ignore"):
        G = np.asarray(D.crossprod(), dtype=np.float64)
    if not np.all(np.isfinite(G)):
        return None
    dg = np.diag(G)
    # squares near the limits of double precision lose the column's scale
    if np.any(dg > 1e280) or np.any((dg > 0) & (dg < 1e-280)):
        return None
    ch = _chol(D, G, tol)
    if ch is None:
        return None
    R, rank, pivot = ch
    ctr = _center(D, G, R, rank, pivot)
    centered = None
    if ctr is not None:
        R, centered = ctr
    return DesignQR(D, D, R, rank, pivot, tol, colexp, centered)


def qr(x: Any, tol: float = 1e-7) -> DesignQR:
    """The QR factorization of a design, as R's ``qr()`` of a design matrix.

    Parameters
    ----------
    x
        A :class:`Design`, or a numeric matrix (which :func:`design_matrix`
        wraps as a dense design). Weights are a row scale: ``qr(D * np.sqrt(w))``.
    tol
        The tolerance of the rank: a column is dropped when its residual
        norm after the columns before it is below ``tol`` times its norm
        (``lm()``'s rule and default, 1e-7).

    Returns
    -------
    DesignQR
        With ``rank``, ``pivot`` (0-based) and the methods ``coef(y)``,
        ``fitted(y)``, ``resid(y)``, ``qty(y)``, ``qy(y)``, ``Q()``,
        ``R()`` and ``solve(b)``.

    Notes
    -----
    The factor comes from X'X computed by the structured kernels, so a fit
    never forms X. ``rank`` and ``pivot`` are those of ``lm()`` (and of R's
    ``qr()`` of the same design), and the coefficients are refined to the
    accuracy of a dense QR. A design whose squares overflow or underflow
    is factored with its columns scaled by powers of two.

    Differences from R's ``qr()`` of an ``XtX`` design:

    * ``pivot`` is 0-based (R's is 1-based), and ``rank`` columns are kept.
    * ``coef()`` gives NaN for an aliased column, where R gives NA.
    * A design made from a plain numeric matrix whose first column is all
      ones is centered: every other column is shifted by its (weighted)
      mean, an exact transform that keeps ``X'X`` accurate when the columns
      are far from zero (as R does for dense designs). A design made from a
      formula is centered as in R, by shifting the numeric variables whose
      mean is large against their spread, when that is an exact transform.
    * When the squares of the entries overflow or underflow, the columns
      are rescaled by powers of two, an exact scaling undone in the
      results. R falls back to the dense ``qr()`` of the matrix.
    * A design made from a float64 Fortran-ordered array (or a view of a
      data frame's values) shares it, without a copy; ``qr()`` then copies
      it, so that later changes to the array do not reach the results.
    * Non-finite entries are an error, as in R. There is no complete ``Q``:
      ``Q()`` is ``n x rank``, ``qty()`` returns the first ``rank`` entries
      and ``qy()`` takes ``rank`` values. Signs of ``R``, ``Q`` and ``qty()``
      can differ from a Householder QR (the diagonal of ``R`` is positive).

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> d = pd.DataFrame({"y": [1.0, 2, 4, 3, 6], "x": [1.0, 2, 3, 4, 5]})
    >>> d["x2"] = 2 * d["x"]
    >>> q = XtX.qr(XtX.design_matrix("~ x + x2", d))
    >>> q.rank, q.pivot
    (2, array([0, 1, 2]))
    >>> q.coef(d["y"].to_numpy())
    array([-0.1,  1.1,  nan])
    """
    from ._remote import _RemoteRows

    if isinstance(x, _RemoteRows):
        raise NotImplementedError("qr() is not available on a remote design: solve the normal equations from "
                                  "crossprod() and `D.T @ y`, or build the design from a data frame.")
    if not isinstance(x, Design):
        x = design_matrix(x)
    if not (isinstance(tol, (int, float)) and np.isfinite(tol) and tol >= 0):
        raise ValueError("`tol` must be a non-negative number.")
    tol = float(tol)
    D = _snapshot(x)
    out = _factor(D, tol)
    if out is not None:
        out.design = x
        return out
    if not design_finite(D):
        raise ValueError("NA/NaN/Inf in 'x'")
    # finite entries whose squares overflow or underflow: factor the design
    # with its columns scaled by powers of two (the rule of the pivoting is
    # relative to each column's norm, so the pivots are those of X), and
    # undo the scaling in the results. The exponents are kept, not 2^-e,
    # which can overflow (entries near 1e-310).
    X = D._fill_rows(0, D.n)  # (read only)
    mx = np.max(np.abs(X), axis=0) if D.n else np.zeros(D.p)
    e = np.zeros(D.p, dtype=np.int64)
    nz = mx > 0
    e[nz] = np.frexp(mx[nz])[1]
    Ds = design_matrix(np.asfortranarray(np.ldexp(X, -e)))
    out = _factor(Ds, tol, e)
    if out is None:
        raise ValueError("The squares of some entries of the design overflow or underflow.")
    out.design = x
    return out
