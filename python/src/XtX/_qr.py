"""The QR factorization of a design (a port of r/R/qr.R).

``qr(D)`` factors a design as R's ``qr()`` does for an ``xtx_matrix``: not
by Householder reflections on the dense matrix, but from X'X, which the
structured kernels give without forming X. The columns kept and their order
are those of ``lm()`` (the limited pivoting of LINPACK's ``dqrdc2``, as a
pivoted Cholesky factorization of X'X in the C core shared with R); columns
too close to the threshold to be judged from X'X are checked against the
data. The coefficients are refined from the residuals, which recovers the
accuracy the normal equations lose. A badly conditioned design has its
columns centered for the factor, which passes over the rows then correct (as
in R, see :func:`_again`).

A remote design is factored by the same steps from X'X summed by the
database (:func:`_factor_remote`, ``_qr_remote.py``).

Pivots are 0-based here (as in ``scipy.linalg.qr(pivoting=True)``); R's are
1-based.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.linalg import lapack, solve_triangular

from ._numpy import unwrap
from . import _core, _ops, _qr_remote
from ._design import Design, _as_float_matrix, design_finite, from_array
from ._graph import eager
from ._remote import RemoteDesign
from ._remote_columns import RemoteColumn
from ._remote_scaled import RemoteScaled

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


def _norms(Z: Any) -> np.ndarray:
    """The Euclidean norms of the columns of a product with the design."""
    return _qr_remote.norms(Z) if isinstance(Z, RemoteColumn) else _core.col_norms(Z)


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


def _resid2(x, G, R, rank, pivot, cols, tol):
    """Residual and column norms of the suspects `cols` for the shared recheck
    rule. Project them on the columns accepted before each, and correct the
    projection from the data until the residuals are settled (once, but for
    columns that X'X barely tells apart); infinite when they never are."""
    acc = pivot[:rank]
    p, k = G.shape[0], len(cols)
    dg = np.diag(G)[cols]
    M = np.zeros((p, k), order="F")
    A = []
    for u, j in enumerate(cols):
        Au = acc[:int(np.sum(acc < j))]
        A.append(Au)
        Ra = R[:len(Au), :len(Au)]
        M[j, u] = 1.0
        M[Au, u] = -_solve_normal(Ra, G[Au, j].reshape(-1, 1))[:, 0]
    # a column's norm is sqrt(G[j, j]), accurate to rounding, unless
    # G[j, j] is zero (possibly underflow): then it comes from the data
    dz = dg == 0
    E = np.zeros((p, k), order="F")
    E[cols, np.arange(k)] = 1.0
    last = None
    while True:
        h = x.T @ (x @ M)
        step = np.zeros(k)
        for u in range(k):
            a = len(A[u])
            cf = _solve_normal(R[:a, :a], h[A[u], u].reshape(-1, 1))[:, 0]
            M[A[u], u] -= cf
            step[u] = np.sqrt(abs(h[A[u], u] @ cf))
        nrm = _norms(x @ np.asfortranarray(np.column_stack([M, E[:, dz]])))
        residual = nrm[:k]
        norm = np.sqrt(dg)
        norm[dz] = nrm[k:]
        settled = _core.qr_settled(residual, norm, step, norm if last is None else last, tol)
        if settled:
            return (residual if settled > 0 else np.full(k, np.inf)), norm
        last = step


def _chol(x, G, tol):
    """Pivoted Cholesky factor of G = X'X with lm()'s rule (the C core's
    loop). Columns whose residual norm is too small to judge from G, by its
    own size or by the coefficients on the other columns, or whose norm in G
    is zero, are suspects: their residual norms are computed from the data.
    Returns (R, rank, pivot, sure) (pivot 0-based), where `sure` is False when
    one of them is independent, so that X'X does not tell the rank
    (_again()), or None when a column with a zero norm in G is not zero in the
    data (its square underflowed)."""
    p = G.shape[0]
    dg = np.diag(G).copy()
    remote = not isinstance(x, Design)
    minabs = _min_nonzero(x) if np.any(dg == 0) and not remote else 0.
    plan = _core.qr_plan(dg, x.n, tol, minabs, remote)
    if plan is None:
        return None
    dres, lower, kappa2 = plan
    if lower is not None:
        try:
            Rw = np.linalg.cholesky(G).T
        except np.linalg.LinAlgError:
            Rw = None
        sure = Rw is not None and np.all(np.isfinite(np.diag(Rw))) and np.all(np.diag(Rw) > lower)
        if sure and _kappa2(Rw) < kappa2:
            return np.ascontiguousarray(Rw), p, np.arange(p), True
    R, rank, pivot, suspects = _core.chol_pivot(G, tol, x.n, dres)
    pivot = pivot.astype(np.intp) - 1
    # (blocks of suspects, those with a zero norm first, until one is independent)
    suspects = suspects[np.argsort(dg[suspects - 1] > 0, kind="stable")]
    for i in range(0, len(suspects), 32):
        some = suspects[i:i + 32]
        res, norm = _resid2(x, G, R, rank, pivot, some.astype(np.intp) - 1, tol)
        verdict = _core.qr_recheck(dg, some, res, norm, tol)
        if verdict != 1:
            return (R, rank, pivot, False) if verdict else None
    return R, rank, pivot, True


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
        mu = _core.center_shift(a)
        if mu:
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
    m = _core.center_rows(p)
    if not m or n == 0:
        return None
    rng = np.random.default_rng(20261209)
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
    if np.linalg.matrix_rank(X0) < p:
        return None
    Tm = np.linalg.lstsq(X0, X1, rcond=None)[0]
    Tm = _core.center_check(np.matmul(X0, Tm, order="F"), X1, Tm)
    del X1
    if Tm is None:
        return None
    # Each column inherits the shifted variables of its term.
    member = np.zeros((len(shift), p), dtype=np.int32, order="F")
    ids = {name: i for i, name in enumerate(shift)}
    for t in base._structure.terms:
        for c in t.components:
            if c.var in ids:
                member[ids[c.var], t.off:t.off + t.count] = 1
    X1u = build({v: 1.0 for v in shift})
    K = np.round(np.linalg.lstsq(X0, X1u, rcond=None)[0])
    Tx = _core.center_closed(K, member, np.array(list(shift.values())), Tm)
    return Tm if Tx is None else Tx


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
        return T, Dsh.__matmul__, Dsh.T.__matmul__, Gs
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


def _passes(S, gram, tol):
    """The k x k factor of k columns, not triangular, from their
    cross-product S and passes over the data (xtx_qr_pass() of the C core):
    gram(W) gives their product with X W, for the k x h coefficients W."""
    start = _core.qr_split(S)
    if start is None:
        return None
    R, W, order = start
    again = W.shape[1] > 0
    for _ in range(_core.QR_PASSES):
        if not again:
            break
        out = _core.qr_pass(R, W, gram(W), order, tol)
        if out is None:
            return None
        R, W, again = out
    A = np.empty_like(R)
    A[:, order - 1] = R
    return A


def _again(x, G, ch, ctr, tol):
    """The factor of a badly conditioned X'X (`ch`: _chol()) from better
    sources: the centered design X~ = X T (`ctr`: T, its products and its
    cross-product, or None), then passes over the rows (_passes()). Returns (R,
    rank, pivot, centered), or None.

    The normal equations lose about kappa^2 * eps (kappa: the condition number
    of X with columns scaled to unit norm, see DesignQR._coef()): refinement
    recovers the coefficients but not R, hence the covariance matrix of a fit.
    The passes run where the loss could exceed about 1e-8, or when X'X could
    not tell the rank: they then give the factor of all columns, and lm()'s
    rule is applied to it."""
    R, rank, pivot, sure = ch
    p = G.shape[0]
    cols = pivot[:rank] if sure else np.flatnonzero(np.diag(G) > 0)
    # (not when one of these columns of X~ uses another column of X)
    if ctr is not None and np.any(np.delete(ctr[0], cols, axis=0)[:, cols] != 0):
        ctr = None
    at = np.ix_(cols, cols)
    A = None
    if ctr is None and sure:
        A = R[:rank, :rank]
        if _kappa2(A) <= _core.QR_AGAIN:
            return R, rank, pivot, None
    if ctr is None:
        mult, xty, S = x.__matmul__, x.T.__matmul__, G[at]
    else:
        T, mult, xty, Gs = ctr
        S = Gs[at]
        Ti = solve_triangular(T[at], np.eye(len(cols)), lower=False)
        try:
            A = np.linalg.cholesky(S).T
        except np.linalg.LinAlgError:
            pass

    def gram(W):
        out = np.empty_like(W)
        for i in range(0, W.shape[1], 32):
            M = np.zeros((p, min(32, W.shape[1] - i)), order="F")
            M[cols] = W[:, i:i + 32]
            out[:, i:i + 32] = np.asarray(xty(mult(M)))[cols]
        return out

    if sure and ctr is not None and A is not None and _kappa2(A) <= _core.QR_AGAIN:
        R11 = A @ Ti
    else:
        A = _passes(S, gram, tol)
        if A is None:
            return None
        R11, rank, pivot = _core.qr_rule(A if ctr is None else A @ Ti, x.n, 0.0 if sure else tol,
                                         (cols + 1).astype(np.int32), p)
        pivot = pivot.astype(np.intp) - 1
        if ctr is not None:
            A = _core.qr_rule(A[:, np.isin(cols, pivot[:rank])], x.n, 0.0)[0]
    keep, al = pivot[:rank], pivot[rank:]
    R = np.zeros_like(R)
    R[:rank, :rank] = R11 = R11[:rank, :rank]
    R[:rank, rank:] = _bs(R11, G[np.ix_(keep, al)], True)
    if ctr is None or np.any(T[np.ix_(al, keep)] != 0):
        return R, rank, pivot, None
    return R, rank, pivot, {"T": T[np.ix_(keep, keep)], "Rt": A[:rank, :rank], "G": Gs, "mult": mult, "xty": xty}


# ----------------------------------------------------------------------
# The factorization
# ----------------------------------------------------------------------


def _refine(residual, R11, keep, b, p, enough):
    """Iterative refinement of b, the solution of R11'R11 b = X'Y for the
    columns `keep` of a design (R11 their factor; `residual` gives
    X'(Y - X b) for all p coefficients b). Stops once the correction is at the
    level of rounding, or stops shrinking, or is relatively smaller than
    `enough`. A response whose residual or correction is not finite (entries
    near the largest double) keeps its last finite coefficients."""
    last = np.inf
    for _ in range(_core.QR_STEPS):
        full = np.zeros((p, b.shape[1]))
        full[keep] = np.where(np.isfinite(b), b, 0.0)  # (a response with missing values has none, and keeps them)
        with np.errstate(over="ignore", invalid="ignore"):
            r = residual(full)
            db = _solve_normal(R11, r[keep])
        b, last = _core.qr_update(b, db, last)
        if last <= enough:
            break
    return b


class DesignQR:
    """The QR factorization of a design, made by :func:`qr`.

    ``rank`` and ``pivot`` (0-based; the first ``rank`` entries are the
    columns kept, in increasing order) are those of ``lm()``. The methods
    take responses ``y`` of one or several columns; the design is never
    formed for the products.

    For a remote design, ``y`` is what ``D.T @ y`` takes: a column of the table
    or a SQL expression (a string), a column of the design, or a list of them.
    ``coef(y)`` and ``qty(y)`` return arrays, usually from one scan each.
    ``fitted(y)``, ``resid(y)``, ``qy(y)`` and ``Q()`` have one row per row of the
    table, which stays there: they return a lazy :class:`RemoteColumn` (its
    ``to_frame()`` names the values ``.fitted``, ``.resid``, ``.qy`` and ``.Q``,
    numbered from 1 when there are several).
    """

    def __init__(self, design: Any, x: Any, R: np.ndarray, rank: int, pivot: np.ndarray,
                 tol: float, colexp: np.ndarray | None = None, centered: dict | None = None,
                 G: np.ndarray | None = None, xty: Any = None):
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
        # a remote design: X'X, and the function that gives X'Y
        self._G = G
        self._xty = xty if xty is not None else x.T.__matmul__  # (a method, not a lambda, which pickle refuses)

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
        if self._G is not None and rows is None:
            return (*_qr_remote.response(self._x, y), None)
        Y, vec = _as_float_matrix(y, self.design.n if rows is None else rows, "y")
        # (a lazy column is not scaled: its values stay in the database)
        split = _core.response_split(Y) if self._G is None else None
        if split is None:
            return Y, vec, None
        return split[0], vec, split[1]

    @staticmethod
    def _out(a: np.ndarray, vec: bool, bands, col_exp=None) -> np.ndarray:
        if bands is not None:
            a = _core.response_restore(a, bands, col_exp)
        elif col_exp is not None:
            a = np.ldexp(a, -col_exp[:, None])
        return a[:, 0] if vec else a

    def _rows(self, a: Any, vec: bool, bands, name: str) -> Any:
        """A result with one row per row of the design."""
        a = self._out(a, vec, bands)
        return _qr_remote.label(a, name) if isinstance(a, RemoteColumn) else a

    def _coef(self, Y: np.ndarray) -> np.ndarray:
        """Least squares coefficients of the first `rank` pivoted columns
        (in the scaled columns of the dense fallback), refined on the
        residuals (_refine()). Each step costs one product and one
        crossproduct with the design."""
        x = self._x
        keep = self._keep()
        if self.rank == 0:
            return np.zeros((0, Y.shape[1]))
        cc = self._centered
        if cc is None:
            R11, xty, mult, G = self._R11(), self._xty, lambda B: x @ B, self._G
        else:
            # X~'Y on the shifted design, solved with its well-conditioned
            # factor, and mapped back (beta = T beta~)
            R11, xty, mult, G = cc["Rt"], cc["xty"], cc["mult"], cc["G"]
        h = xty(Y)
        b = _solve_normal(R11, h[keep])
        # The normal equations lose about kappa^2 * eps of accuracy, where
        # kappa is the condition number of X with columns scaled to unit
        # norm (Cholesky is insensitive to column scaling). When that is
        # already at the level of rounding, refinement cannot help.
        # In memory, a centered design is always refined: the factor does not
        # tell that Y, far from zero as the columns of X were, loses accuracy
        # in X~'Y (coefficients measured 3 to 20 times less accurate without
        # it, against exact sums; one more pass, ~1% of qr() + coef), as in R.
        # A remote design (G) is refined from the moments already summed,
        # without another scan, unless it is so badly conditioned (columns
        # nearly collinear, or far from zero and not centered) that they have
        # lost the digits. Each step is then a scan. A step multiplies the
        # error by about its first relative size, so that after a correction
        # below sqrt(eps) the next would be at the level of rounding.
        kappa2 = _kappa2(R11)
        if kappa2 > _core.QR_REFINE or (cc is not None and self._G is None):
            rows = self._G is None or kappa2 > _core.QR_CENTER
            b = _refine((lambda B: xty(Y - mult(B))) if rows else (lambda B: h - G @ B), R11, keep, b, x.p,
                        0.0 if self._G is None else np.sqrt(np.finfo(float).eps))
        return b if cc is None else cc["T"] @ b

    def _fitted(self, Y: Any) -> Any:
        b = self._full(self._coef(Y))
        if self._G is not None and not np.all(np.isfinite(b)):
            raise ValueError("`y` has missing or infinite values, so its coefficients are NaN: leave those rows out of "
                             "the design, for instance with `filter()`.")
        return self._x @ b

    # ---- the methods (R: qr.coef, qr.fitted, ...) --------------------------

    def R(self) -> np.ndarray:
        """The p x p upper triangular factor, columns in pivoted order
        (R's ``qr.R()``)."""
        if self._e is not None:
            return np.ldexp(self._R, self._e[self.pivot])
        return self._R.copy()

    @eager
    def coef(self, y: Any) -> np.ndarray:
        """Least squares coefficients of ``y``; NaN for the columns not kept
        (R: ``qr.coef()``, NA)."""
        Y, vec, bands = self._y(y)
        b = self._full(self._coef(Y), np.nan)
        return self._out(b, vec, bands, self._e)

    @eager
    def fitted(self, y: Any) -> np.ndarray:
        """The fitted values (the projection of ``y`` on the kept columns)."""
        Y, vec, bands = self._y(y)
        return self._rows(self._fitted(Y), vec, bands, ".fitted")

    @eager
    def resid(self, y: Any) -> np.ndarray:
        """The residuals ``y - fitted(y)``."""
        Y, vec, bands = self._y(y)
        return self._rows(Y - self._fitted(Y), vec, bands, ".resid")

    @eager
    def qty(self, y: Any) -> np.ndarray:
        """The first ``rank`` entries of Q'y."""
        Y, vec, bands = self._y(y)
        keep = self._keep()
        out = _bs(self._R11(), self._xty(Y)[keep], True)
        return self._out(out, vec, bands)

    @eager
    def qy(self, y: Any) -> np.ndarray:
        """Q y for ``y`` with ``rank`` rows (n values: Q is n x rank)."""
        Z, vec, bands = self._y(y, self.rank)
        return self._rows(self._x @ self._full(_bs(self._R11(), Z)), vec, bands, ".qy")

    @eager
    def Q(self) -> np.ndarray:
        """The n x rank matrix Q (R's ``qr.Q()``; not the complete Q)."""
        if self._G is not None and self.rank == 0:
            raise ValueError("The rank of the design is 0: Q has no columns.")
        return self._rows(self._x @ self._full(_bs(self._R11(), np.eye(self.rank))), False, None, ".Q")

    @eager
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
    ch = _chol(D, G, tol)
    if ch is None:
        return None
    R, rank, pivot, sure = ch
    centered = None
    # Centering costs a shifted copy of the numeric variables and one more
    # cross-product, so it is done only where X'X could lose about 2e-10
    # (with a margin for the estimate of kappa).
    if not sure or (rank > 1 and _kappa2(R[:rank, :rank]) > _core.QR_CENTER):
        ctr = _centering(D)
        if ctr is not None and not np.all(np.isfinite(ctr[3])):
            ctr = None
        out = _again(D, G, ch, ctr, tol)
        if out is None:
            return None
        R, rank, pivot, centered = out
    return DesignQR(D, D, R, rank, pivot, tol, colexp, centered)


def _factor_remote(x: Any, tol: float, y: Any) -> DesignQR:
    """The factorization of a remote design, as R's xtx_qr_remote(). The
    numeric variables far from zero are always shifted: X'X follows from that
    of the shifted design, so it costs no other scan. When `y` is given, X'y
    comes from the same scan."""
    Y = None if y is None else _qr_remote.response(x, y)[0]
    T = None
    ctr = _qr_remote.centering(x)
    if ctr is not None:
        T, xs = ctr
        Gs, hs = _qr_remote.moments(xs, Y)
        if np.all(np.isfinite(Gs)):
            _qr_remote.remember_rows(x, xs)
            Ti = solve_triangular(T, np.eye(x.p), lower=False)
            G = Ti.T @ Gs @ Ti
            G = (G + G.T) / 2
            h = None if hs is None else Ti.T @ hs
        else:
            T = None
    if T is None:
        G, h = _qr_remote.moments(x, Y)
    if not np.all(np.isfinite(G)):
        raise ValueError("NA/NaN/Inf in 'x'")
    ch = _chol(x, G, tol)
    if ch is not None:
        R, rank, pivot, sure = ch
        if not sure or (rank > 0 and (T is not None or _kappa2(R[:rank, :rank]) > _core.QR_AGAIN)):
            ctr = None if T is None else (T, _qr_remote.mult(x, xs), _qr_remote.xty(xs, Y, hs), Gs)
            ch = _again(x, G, ch, ctr, tol)
        else:
            ch = R, rank, pivot, None
    if ch is None:
        raise ValueError("The columns of the design are too nearly collinear for a factor of X'X, or the squares of some entries underflow.")
    R, rank, pivot, centered = ch
    return DesignQR(x, x, R, rank, pivot, tol, centered=centered, G=G, xty=_qr_remote.xty(x, Y, h))


@eager
def qr(x: Any, tol: float = 1e-7, *, y: Any = None) -> DesignQR:
    """The QR factorization of a design, as R's ``qr()`` of a design matrix.

    Parameters
    ----------
    x
        A :class:`Design`, a remote design (:class:`RemoteDesign`), or a numeric matrix (which
        :func:`from_array` wraps as a dense design). Weights are a row scale: ``qr(D * np.sqrt(w))``,
        and ``qr(np.sqrt(D.column("w")) * D)`` for a remote design (whose responses are scaled too,
        ``np.sqrt(D.column("w")) * D.column("y")``).
    tol
        The tolerance of the rank: a column is dropped when its residual
        norm after the columns before it is below ``tol`` times its norm
        (``lm()``'s rule and default, 1e-7).
    y
        For a remote design, the responses of a later ``coef(y)`` or ``qty(y)``: the scan that sums X'X then
        sums X'y too, and these methods read nothing more. A design in memory takes no ``y``.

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
    accuracy of a dense QR. So is the factor, hence standard errors: when
    X'X has lost too many digits (nearly collinear columns, powers of a
    variable), one or two more passes over the rows correct the few columns
    concerned. A pass costs about as much as ``coef()`` with a response per
    such column. A design whose squares overflow or underflow is factored with
    its columns scaled by powers of two.

    The rows of a remote design stay in the database. ``qr()`` reads a sample of 2000 rows of the numeric
    variables, which chooses the constants subtracted from those far from zero, and sums X'X in one scan. Two
    more scans check columns too close to collinear to be judged from X'X. The coefficients are refined from
    the moments, without another scan. For a badly conditioned design (columns nearly collinear, or far from
    zero and not centered) one or two more scans correct the factor, and the coefficients are refined from the
    rows, with one to three scans. Results with a value per
    row are lazy columns (see :class:`DesignQR`). Entries whose squares overflow or underflow are an error
    there, as in R.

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
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2, 4, 3, 6], "x": [1.0, 2, 3, 4, 5]})
    >>> d["x2"] = 2 * d["x"]
    >>> q = XtX.qr(model_matrix("~ x + x2", d, materializer=XtX.FormulaicMaterializer))
    >>> q.rank, q.pivot
    (2, array([0, 1, 2]))
    >>> q.coef(d["y"].to_numpy())
    array([-0.1,  1.1,  nan])
    """
    x = unwrap(x)
    remote = isinstance(x, (RemoteDesign, RemoteScaled))
    if y is not None and not remote:
        raise TypeError("`y` is for remote designs: give the response of a design in memory to the methods, as in "
                        "`qr(x).coef(y)`.")
    if not remote:
        x = from_array(x)
        if not isinstance(x, Design):  # (a combination of designs or a column subset: its dense matrix)
            x = from_array(x.to_numpy(), names=x.columns)
    if not (isinstance(tol, (int, float)) and np.isfinite(tol) and tol >= 0):
        raise ValueError("`tol` must be a non-negative number.")
    tol = float(tol)
    if remote:
        return _factor_remote(x, tol, y)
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
    Ds = from_array(np.asfortranarray(np.ldexp(X, -e)))
    out = _factor(Ds, tol, e)
    if out is None:
        raise ValueError("The squares of some entries of the design overflow or underflow.")
    out.design = x
    return out
