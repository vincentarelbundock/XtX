"""The QR factorization of a design (as r/R/qr.R).

``qr(D)`` factors a design as R's ``qr()`` does for an ``xtx_matrix``: not
by Householder reflections on the dense matrix, but from X'X, which the
structured kernels give without forming X. The columns kept and their order
are those of ``lm()`` (the limited pivoting of LINPACK's ``dqrdc2``, as a
pivoted Cholesky factorization of X'X).

The C core decides everything (``xtx_qr_factor()`` and ``xtx_qr_solve()`` in
c/src/chol.c): which columns are checked against the data, when a badly
conditioned design has its columns centered or its factor corrected by passes
over the rows, and how the coefficients are refined. It asks for the products
with the design that it needs, which :class:`_Products` computes, in memory or
in a database (``_qr_remote.py``).

Pivots are 0-based here (as in ``scipy.linalg.qr(pivoting=True)``); R's are
1-based.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular

from ._numpy import unwrap
from . import _core, _ops, _qr_remote
from ._design import Design, _as_float_matrix, design_finite, from_array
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
# Centering of a badly conditioned design
# ----------------------------------------------------------------------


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
    """T and the design X~ = X T with its numeric variables shifted: for a
    structured design, the variables whose mean is large compared with
    their spread are shifted, as in R (None when there are none, or no such
    T exists); for a dense design (no variables), every column but the
    intercept (the first, all ones) is shifted by its weighted mean, an
    exact transform whatever the shift."""
    base = x._unscaled() if x._scale is not None else x
    if base._structure is not None:
        shift = _shifted_variables(base)
        if not shift:
            return None
        T = _core.center_terms(base._core_design(), list(shift), list(shift.values()))
        if T is None:
            T = _shift_matrix(base, shift)
        if T is None:
            return None
        xs = _map_components(base, lambda c: replace(c, values=np.asfortranarray(c.values - shift[c.var]))
                             if c.kind == "n" and c.values.shape[1] == 1 and c.var in shift else c)
    else:
        X = base.to_numpy()
        w = None if x._scale is None else x._scale**2
        c = base.sum(weights=w) / (x.n if w is None else w.sum())
        if not (np.all(np.isfinite(c)) and np.all(X[:, 0] == 1.0)):
            return None
        c[0] = 0.0
        X -= c  # (a copy)
        T = np.eye(x.p)
        T[0] -= c
        xs = from_array(X)
    return T, xs if x._scale is None else xs._scaled(x._scale)


# ----------------------------------------------------------------------
# The factorization
# ----------------------------------------------------------------------


class _Products:
    """The products with the design `x` that the C core asks for while it
    factors it (``xtx_qr_ask`` in c/include/xtx_core.h). It keeps what the
    factorization needs later: the shifted design X~ = X T (`xs`, `T`), its
    X~'X~ (`Gs`) and, for a remote design, X'Y and X~'Y for the responses `Y`
    (`xty`, by design), from the scan that sums X'X."""

    def __init__(self, x: Any, Y: RemoteColumn | None = None):
        self.x, self.Y = x, Y
        self.remote = not isinstance(x, Design)
        self.xs = self.T = self.Gs = None
        self.xty: dict = {}

    def __call__(self, what: str, W: np.ndarray | None) -> Any:
        shifted = what.startswith("shifted")
        x = self.xs if shifted else self.x
        if what.endswith("gram"):
            G, self.xty[shifted] = _qr_remote.moments(x, self.Y) if self.remote else (x.crossprod(), None)
            if shifted:
                self.Gs = G
            return G
        if what.endswith("products"):
            return x.T @ (x @ W)
        if what == "norms":
            Z = x @ W
            return _qr_remote.norms(Z) if self.remote else _core.col_norms(Z)
        if what == "smallest":
            return _min_nonzero(x)
        if what == "rows":
            if self.remote and self.xs is not None:
                _qr_remote.remember_rows(x, self.xs)
            return x.n
        found = _qr_remote.centering(x) if self.remote else _centering(x)  # "shift"
        if found is not None:
            self.T, self.xs = found
        return self.T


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

    def __init__(self, products: _Products, tol: float, colexp: np.ndarray | None, rank: int, pivot: np.ndarray,
                 R: np.ndarray, G: np.ndarray, Rt: np.ndarray | None):
        self.design = products.x
        # the design the products use: a copy of dense storage the caller can change, with its
        # columns scaled by 2^-colexp in the rare dense fallback
        self._x = products.x
        self._R = R
        self.rank = rank
        self.pivot = pivot
        self.tol = tol
        self._e = colexp
        keep = np.ix_(pivot[:rank], pivot[:rank])
        # the shifted design X~ = X T, the factor of its columns kept, and those columns of T and of X~'X~
        self._centered = None if Rt is None else dict(x=products.xs, Rt=Rt[:rank, :rank], T=products.T[keep],
                                                      G=products.Gs[keep] if products.remote else None)
        # a remote design: X'X of the columns kept, and X'Y for the responses of qr(), of the two designs
        self._G = G[keep] if products.remote else None
        self._Y = products.Y
        self._h, self._hs = products.xty.get(False), products.xty.get(True)
        if self._h is None and self._hs is not None:
            self._h = solve_triangular(products.T, self._hs, trans="T")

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

    def _xty(self, x: Any, Y: Any) -> np.ndarray:
        """X'Y for the design, or X~'Y for the shifted one."""
        if self._Y is not None and _qr_remote.same(self._Y, Y):
            return self._h if x is self._x else self._hs
        return x.T @ Y

    def _coef(self, Y: Any) -> np.ndarray:
        """Least squares coefficients of the first `rank` pivoted columns
        (in the scaled columns of the dense fallback), refined on the
        residuals (xtx_qr_solve() of the C core). A centered design gives X~'Y,
        solved with its well-conditioned factor, and mapped back (beta = T
        beta~)."""
        keep = self._keep()
        x, R11, G, T = self._x, self._R11(), self._G, None
        if self._centered is not None:
            x, R11, G, T = (self._centered[k] for k in ("x", "Rt", "G", "T"))
            if G is not None:
                Y = _qr_remote.on(x, Y)

        def residual(_: str, B: np.ndarray) -> np.ndarray:
            return (x.T @ (Y - x @ self._full(B)))[keep]

        with np.errstate(over="ignore", invalid="ignore"):
            b = _core.qr_solve(residual, R11, self._xty(x, Y)[keep], G, T is not None)
        return b if T is None else T @ b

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

    def coef(self, y: Any) -> np.ndarray:
        """Least squares coefficients of ``y``; NaN for the columns not kept
        (R: ``qr.coef()``, NA)."""
        Y, vec, bands = self._y(y)
        b = self._full(self._coef(Y), np.nan)
        return self._out(b, vec, bands, self._e)

    def fitted(self, y: Any) -> np.ndarray:
        """The fitted values (the projection of ``y`` on the kept columns)."""
        Y, vec, bands = self._y(y)
        return self._rows(self._fitted(Y), vec, bands, ".fitted")

    def resid(self, y: Any) -> np.ndarray:
        """The residuals ``y - fitted(y)``."""
        Y, vec, bands = self._y(y)
        return self._rows(Y - self._fitted(Y), vec, bands, ".resid")

    def qty(self, y: Any) -> np.ndarray:
        """The first ``rank`` entries of Q'y."""
        Y, vec, bands = self._y(y)
        keep = self._keep()
        out = _bs(self._R11(), self._xty(self._x, Y)[keep], True)
        return self._out(out, vec, bands)

    def qy(self, y: Any) -> np.ndarray:
        """Q y for ``y`` with ``rank`` rows (n values: Q is n x rank)."""
        Z, vec, bands = self._y(y, self.rank)
        return self._rows(self._x @ self._full(_bs(self._R11(), Z)), vec, bands, ".qy")

    def Q(self) -> np.ndarray:
        """The n x rank matrix Q (R's ``qr.Q()``; not the complete Q)."""
        if self._G is not None and self.rank == 0:
            raise ValueError("The rank of the design is 0: Q has no columns.")
        return self._rows(self._x @ self._full(_bs(self._R11(), np.eye(self.rank))), False, None, ".Q")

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
    """Ensure the factor and subsequent products see the same values."""
    if D._owns_storage() and D._scale is None:
        return D
    if D._structure is not None and D._structure.borrowed:
        # Only single-column numeric components can borrow input. Keep
        # repeated uses of the same component shared in the snapshot.
        copies = {}

        def freeze(c):
            if c.kind != "n" or c.values.shape[1] != 1:
                return c
            if id(c) not in copies:
                copies[id(c)] = replace(c, values=c.values.copy())
            return copies[id(c)]

        out = _map_components(D, freeze)
        out._structure.borrowed = False
    else:
        out = D._unscaled()
        if D._shared:
            out._dense = np.array(D._dense, order="F")
            out._shared = False
            out._cache = {}
    if D._scale is not None:
        out._scale = D._scale.copy()
    return out


def _factor(x: Any, tol: float, colexp: np.ndarray | None = None, Y: RemoteColumn | None = None) -> DesignQR | int:
    """The factorization of x, or a negative number: -1 when X'X is not finite, -2 when it gives no factor."""
    products = _Products(x, Y)
    with np.errstate(all="ignore"):
        rank, pivot, *factors = _core.qr_factor(products, x.p, tol, products.remote)
    return rank if rank < 0 else DesignQR(products, tol, colexp, rank, pivot.astype(np.intp) - 1, *factors)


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
        out = _factor(x, tol, Y=None if y is None else _qr_remote.response(x, y)[0])
        if isinstance(out, int):
            raise ValueError("NA/NaN/Inf in 'x'" if out == -1 else "The columns of the design are too nearly collinear "
                             "for a factor of X'X, or the squares of some entries underflow.")
        return out
    D = _snapshot(x)
    out = _factor(D, tol)
    if not isinstance(out, int):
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
    if isinstance(out, int):
        raise ValueError("The squares of some entries of the design overflow or underflow.")
    out.design = x
    return out
