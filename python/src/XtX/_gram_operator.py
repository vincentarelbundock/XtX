"""The operator v -> (X'WX + diag(ridge)) v without the Gram matrix (R: gram_operator.R).

A design of factors with treatment contrasts and of numeric variables has few distinct combinations of levels. The
weighted sums of products of its numeric variables within each combination (a cell) are enough for all the products,
which then read no row. Additive factors can use a sparse triangle of pairwise sums when this saves work.
The core does all this (core/cells.c). Other designs read their rows. What does not depend on the weights is kept in the
design.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._numpy import floats, unwrap
from . import _core
from ._algebra import DesignCombination, _bounded, _jspec
from ._design import Design, design_finite, from_array, _check_labels, _vector
from ._diagonals import gram_diagonal
from ._options import n_threads
from ._storage import freeze_design


def gram_operator(x: Any, *, weights: Any = None, ridge: Any = 0, blocks: bool = True, rhs: Any = None) -> GramOperator:
    """Multiply by a weighted Gram matrix without forming it.

    The operator stands for X'WX + diag(ridge). It serves iterative solvers, such as conjugate gradients, when `x`
    has too many columns for its Gram matrix. With fewer, ``x.crossprod(weights=w)`` and a direct solver are simpler
    and faster.

    Parameters
    ----------
    x
        A design in memory or a numeric matrix, finite and not empty.
    weights
        Optional finite weights, one per row. With a negative weight, ``precondition()`` raises an error.
    ridge
        A non-negative number, or one per column, added to the diagonal.
    blocks
        Whether ``precondition()`` uses the factors of the design, and not only the diagonal.
    rhs
        Optional vector or matrix with one row per row of `x`, for the attribute ``transpose``. It is not weighted:
        give ``w * y`` for the right-hand side of a weighted regression.

    Returns
    -------
    GramOperator
        With the methods and attributes listed in the notes.

    Notes
    -----
    The methods and attributes of the result:

    * ``mult(v)``, or ``A @ v``: the product with a vector of one value per column of `x`, or a matrix of several.
      SciPy takes the object as an operator, as in ``scipy.sparse.linalg.cg(A, b)``;
    * ``precondition(r)``: an approximate solution of the system with right-hand side ``r``, for a solver to start
      from at each step. It is exact for some designs, such as one factor and its interactions;
    * ``diagonal``: the diagonal of X'WX + diag(ridge);
    * ``transpose``: X' rhs, or None;
    * ``compact``: whether the products use sums by levels of the factors, and no longer read the rows;
    * ``cells``: the number of combinations of levels of these sums, or None.

    The sums by levels need an intercept, factors with treatment contrasts, and a main effect for every factor and
    numeric variable. They are used when they save work. For new weights, make another operator from the same
    design, which keeps the layout of the sums. The operator retains the values
    used to build its diagonal, even if the caller later changes a borrowed array.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 4.0, 3.0, 5.0, 1.0] * 4, "g": list("abcabc") * 4})
    >>> D = model_matrix("~ x * g", d, materializer=XtX.FormulaicMaterializer)
    >>> y = np.arange(24.0)
    >>> A = XtX.gram_operator(D, rhs=y)
    >>> A.cells
    3
    >>> b = A.precondition(A.transpose)
    >>> bool(np.allclose(A.mult(b), D.T @ y))
    True
    """
    x = unwrap(x)
    from ._remote import _RemoteRows

    if isinstance(x, _RemoteRows):
        raise NotImplementedError("gram_operator() needs a design in memory.")
    if not isinstance(blocks, (bool, np.bool_)):
        raise TypeError("`blocks` must be True or False.")
    x = from_array(x)
    if not (x.n and x.p and design_finite(x)):
        raise ValueError("`x` must be a finite design with rows and columns.")
    if weights is not None:
        _check_labels(x, weights)
        weights = np.array(_vector(weights, x.n, "weights"))  # (a copy: the products read them later)
    ridge = np.array(_vector(np.full(x.p, ridge) if np.ndim(ridge) == 0 else ridge, x.p, "ridge"))
    if np.any(ridge < 0):
        raise ValueError("`ridge` must be non-negative.")
    if rhs is not None:
        _check_labels(x, rhs)
        rhs = _operand(rhs, x.n, "rhs")
    return GramOperator(x, weights, ridge, bool(blocks), rhs)


def _operand(v: Any, n: int, what: str) -> np.ndarray:
    """v as finite doubles: a vector of length n or a matrix with n rows."""
    a = np.asfortranarray(floats(v, f"`{what}`"))
    if a.ndim not in (1, 2) or a.shape[0] != n:
        raise ValueError(f"`{what}` must be a numeric vector of length {n} or a matrix with {n} rows.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"`{what}` must be finite.")
    return a


class GramOperator:
    """The operator X'WX + diag(ridge): see :func:`gram_operator`."""

    def __init__(self, x: Any, weights: np.ndarray | None, ridge: np.ndarray, blocks: bool, rhs: np.ndarray | None):
        self.shape = (x.p, x.p)
        solver = 0 if weights is not None and weights.min() < 0 else 2 if blocks else 1
        Y = None if rhs is None else rhs.reshape(x.n, -1, order="F")
        core = _core_design(x)
        state = None
        for moments in (2, 0):  # (without sums by levels when one overflows)
            self._plan = _plan(x, core, moments)
            kind = self._plan[0]
            d = gram_diagonal(x, weights=weights) if kind == 0 else None
            state = _core.gop_build(core, self._plan, solver, weights, ridge, Y, d)
            if state is not None:
                break
        self._numbers, d, product = state
        self.diagonal = d + ridge
        if not np.all(np.isfinite(self.diagonal)):
            raise ValueError("The diagonal of the Gram matrix is not finite.")
        self.compact = bool(kind)
        if not self.compact:
            # Only operators without sufficient moments read rows again.
            self._x, self._weights, self._ridge = freeze_design(x), weights, ridge
        self.cells = int(self._plan[1]) if kind == 1 else None
        self.transpose = None if rhs is None else x.T @ rhs if product is None else product.reshape(
            (x.p, *rhs.shape[1:]), order="F")

    def mult(self, v: Any) -> np.ndarray:
        """The product (X'WX + diag(ridge)) v, for a vector or a matrix."""
        v = _operand(v, self.shape[0], "v")
        B = v.reshape(len(v), -1, order="F")
        if self.compact:
            out = _core.gop_apply(len(v), self._plan, self._numbers, B, False)
        else:
            out = _row_product(self._x, self._weights, B) + self._ridge[:, None] * B
        return out[:, 0] if v.ndim == 1 else out

    # SciPy's names: `A` is an operator for scipy.sparse.linalg.cg(A, b)
    dtype = np.dtype(np.float64)
    matvec = rmatvec = __matmul__ = mult

    def precondition(self, r: Any) -> np.ndarray:
        """An approximate solution v of (X'WX + diag(ridge)) v = r, for a vector or a matrix."""
        r = _operand(r, self.shape[0], "r")
        out = _core.gop_apply(len(r), self._plan, self._numbers, r.reshape(len(r), -1, order="F"), True)
        if out is None:
            raise ValueError("precondition() needs non-negative weights.")
        return out[:, 0] if r.ndim == 1 else out

    def __repr__(self) -> str:
        how = f"{self.cells} cells" if self.cells else "pairs of levels" if self.compact else "rows"
        return f"<XtX Gram operator: {self.shape[0]} x {self.shape[1]}, from {how}>"


def _row_product(x: Any, w: np.ndarray | None, B: np.ndarray) -> np.ndarray:
    """X'W(X B) from the rows."""
    whole = x._structure is not None if isinstance(x, Design) else (
        isinstance(x, DesignCombination) and x._outer is None)
    if whole and _bounded(x):
        return _core.gram_many(_jspec(x, None), w, B, n_threads())
    # Keep at most one bounded panel of projected columns (or one
    # response), even for a long scale chain and many directions.
    width = _core.block_rows(x.n)
    result = np.empty_like(B, order="F")
    for j in range(0, B.shape[1], width):
        panel = slice(j, j + width)
        z = x @ B[:, panel]
        if w is not None:
            z *= w[:, None]
        result[:, panel] = x.T @ z
    return result


def _core_design(x: Any) -> Any:
    return x._core_design() if isinstance(x, Design) and x._structure is not None else None


def _plan(x: Any, core: Any, moments: int) -> np.ndarray:
    """What the core needs to know of the design: kept in it."""
    if core is None:
        return _core.gop_plan(None, x.p, 0)
    if x._scale is not None or not x._verdict():
        moments = 0
    return x._owned_cache(f"gram_plan{moments}", _core.gop_plan, core, x.p, moments)
