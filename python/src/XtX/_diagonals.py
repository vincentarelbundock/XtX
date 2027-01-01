"""diag(X' W X), one value per column, without the product (R: r/R/diagonals.R).

In memory it goes through the row kernels of the C core (core/rows.c, shared with R): the entries of each row of a
design, or of the joint row of a combination (the two rows added before any product), are listed and multiplied, so
that no p x p product is formed. A numeric matrix enters as one term. A column subset takes its parent's result
at its columns.
"""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np

from . import _core
from ._algebra import DesignColumns, DesignCombination, _jspec
from ._design import Design, _LocalMatrix, _as_weights
from ._options import n_threads
from ._numpy import floats, unwrap

_GRAM_DIAG = 6


def gram_diagonal(x: Any, *, weights: Any = None) -> Any:
    """diag(X' diag(weights) X): the weighted sums of squares of the columns, ``(w[:, None] * X**2).sum(0)``.

    p values in the order of the columns, computed without forming X or the p x p Gram matrix: memory of order p
    (per thread) instead of p², and work of order the number of non-zero entries. For column norms, the scaling of
    columns, diagonal (Jacobi) preconditioners, ridge penalties and coordinate descent, and to find the columns with
    no weight.

    Each row's entries are listed (for an indicator, its one; for a numeric variable times an indicator, the
    variable at the level; for other contrasts, their values), and the row's weight times each entry squared is
    added to its column. A design with scaled rows, ``s * D``, gives the squares of the scaled entries (weights
    ``s**2 w``); a :class:`DesignCombination`, ``D1 - D0``, those of its rows, added before they are squared; a
    :class:`DesignColumns`, its parent's values at the columns. A numeric matrix enters as one term. Weights can
    be negative or zero, and a result is then not necessarily positive. ``w x**2`` is formed without an intermediate
    overflow or underflow where it is representable, as in ``X.T @ (w[:, None] * X)``. NaN and Inf give those of the
    dense computation (a non-finite weight meets the zeros of its row).

    Remote designs: one scan, the sums by cell of the factors of each term of ``w`` times the squared product of its
    numeric variables, then the squared contrasts; ``weights`` is a column or SQL expression of the table, or a
    column of the design, and the scale of a :class:`RemoteScaled` multiplies it by ``s**2``.
    """
    from ._remote import _RemoteRows

    x = unwrap(x)
    if isinstance(x, _RemoteRows):
        return _remote_gram_diag(x._base, x._weights(weights), x._s)
    if isinstance(x, DesignColumns):
        return gram_diagonal(x._parent, weights=weights)[x._cols]
    if not isinstance(x, _LocalMatrix):
        X = floats(np.asanyarray(x), "`x`")
        if X.ndim != 2:
            raise ValueError("`x` must be a design or a matrix.")
        x = Design(dense=X)
    w = _as_weights(weights, x.n)
    if x.p == 0:
        return np.zeros(0)
    if isinstance(x, DesignCombination):
        return x._gram(w, _GRAM_DIAG)
    return _core.rows(_GRAM_DIAG, _jspec(x, None), w, None, 1, n_threads())


def _remote_gram_diag(D: Any, w: Any, scale: Any) -> np.ndarray:
    """The column sums of the "squared" design, whose parts have their numeric products squared
    and their contrasts squared entry by entry. Two parts of a term never share a column (each writes the columns of
    its own numeric product), so the square of a column is the square of its one part: no cross terms."""
    from ._remote_columns import RemoteColumn

    terms = D._terms
    sq = [t[:6] + ([c if c is None or isinstance(c, tuple) else np.asfortranarray(c * c) for c in t[6]]
                   if t[6] is not None else None,) + t[7:] for t in terms]
    # Square just the contrasts. The Gram generator forms each scaled
    # numeric square in SQL, preserving its weight as a separate operand.
    squared = copy(D)
    squared._terms = sq
    if isinstance(w, RemoteColumn) and w._design is D:
        w = copy(w)
        w._design = squared
    if scale is not None:
        scale = copy(scale)
        scale._design = squared
    s = None if scale is None else squared._expr(scale, "scale")
    out = np.asarray(squared._colsums_by(None, w, False, squared._nodes(w, scale), diagonal=True, scale=s),
                     dtype=np.float64)
    if squared._n is not None:
        D._remember_n(squared._n)
    return out
