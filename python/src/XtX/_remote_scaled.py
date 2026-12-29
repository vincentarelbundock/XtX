"""Remote designs with scaled rows: ``s * D`` (xtx#8hpj, R's ``Ops.xtx_remote``).

A scale is a number or a one-column lazy column of the design: one factor per row, kept as SQL.  Products are those
of the scaled matrix S X, computed by the unscaled design with weights: X'S W S X has weights s^2 w, X'S y weights
s, the column sums X's w weights s w, and S X b, diag(S X V X'S) are s (X b) and s^2 diag(X V X').
"""

from __future__ import annotations

from ._graph import record

from typing import Any

import numpy as np

from ._design import _reduction_axis
from ._remote_columns import RemoteColumn, _is_number
from ._remote import _in_memory, _RemoteRows, _sql_double


def _double(col: RemoteColumn) -> RemoteColumn:
    """The column as DOUBLE, with its nodes: SQL text such as ``D.column("x > 0")`` can be BOOLEAN, which does not
    multiply."""
    return RemoteColumn._raw(col._design, ["CAST(%s AS DOUBLE)" % e for e in col._sql], col._nodes, col._vec,
                             col._label, col._lgl)


def _scale_column(D: Any, s: Any, op: str) -> RemoteColumn:
    """The scale `s` (a number or a one-column RemoteColumn of D) as a column of D; `op` "/" takes 1 / s."""
    if isinstance(s, RemoteColumn):
        if s._design is not D:
            raise ValueError("A remote design is scaled only by a column of the same design (a subset or a design made "
                             "again from the same data is another design: make the column again on it).")
        if s.k != 1:
            raise ValueError(f"A remote design is scaled by a column with one column, not {s.k}.")
        col = _double(s)
    elif _is_number(s):
        col = RemoteColumn(D, [_sql_double(float(s))], (), vec=True)
    else:
        raise TypeError("A remote design is scaled by a number or a column of the design (`D.column(...)`, `D @ b`): "
                        "an array has a value per row, and remote rows have no order.")
    return 1.0 / col if op == "/" else col


def scaled(D: Any, s: Any, op: str) -> "RemoteScaled":
    """``s * D`` or ``D / s``, D a RemoteDesign or a RemoteScaled (scales multiply)."""
    if isinstance(D, RemoteScaled):
        return RemoteScaled(D._base, D._s * _scale_column(D._base, s, op))
    return RemoteScaled(D, _scale_column(D, s, op))


class RemoteScaled(_RemoteRows):
    """A remote design with scaled rows: ``s * D``, ``D * s``, ``D / s`` or ``-D`` for a :class:`RemoteDesign`
    ``D``, with ``s`` a number or a one-column :class:`RemoteColumn` of ``D`` (one factor per row: ``1 / sd``,
    ``(D.column("y") > 0)``, a function of ``D @ b``).

    Nothing is read when the design is scaled.  Its products are those of the matrix with row i multiplied by
    ``s[i]``, from one scan each, as for ``D``:

    * ``crossprod(weights=w)``: X' diag(s^2 w) X (the Gram matrix uses the squared scale);
    * ``T @ y``: X' diag(s) y (the transposed product uses the scale once);
    * ``sum(weights=w)``: X' (s w); ``mean(weights=w)``: that over n (or the sum of ``w``); ``sum(axis=1)``,
      ``mean(axis=1)``: lazy columns, ``s`` times those of ``D``;
    * ``@ b``: the column ``s * (D @ b)``; ``diag_xvxt`` of :func:`design_products`: diag(S X V X' S), from the
      products ``s * (X u)``, scaled before they are squared;
    * ``design_statistic(stat)`` without ``by``.

    ``weights`` are independent of the scale (a column or SQL expression of the table, or a column of ``D``);
    ``y``, ``weights`` and the scale are columns of ``D``, and ``column()`` makes columns of ``D``.  A missing
    scale (NULL or NaN) makes the products missing, as a missing weight does.  Arrays and lists are refused: an
    array has no row alignment with the remote rows.  ``design_statistic(by=...)`` and
    ``filter()`` are not available on a scaled design (filter ``D`` first, then scale).  The Gram matrix forms
    ``s**2`` in the database: a scale beyond about 1e154 in magnitude overflows there, where the in-memory scaled
    design scales the rows first.

    Examples
    --------
    >>> import duckdb, numpy as np, pandas as pd
    >>> import XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "w": [1.0, 2.0, 1.0, 0.5]})
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer,
    ...                 materializer_params={"table": "d"})
    >>> S = D.column("w") * D
    >>> E = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> bool(np.allclose(S.crossprod(), (d.w.to_numpy() * E).crossprod()))
    True
    >>> bool(np.allclose(S.T @ "y", (d.w.to_numpy() * E).T @ d.y.to_numpy()))
    True
    """

    __array_ufunc__ = None  # (`arr * S` raises: an array has no row alignment with the remote rows)

    def __init__(self, base: Any, s: RemoteColumn):
        self._base, self._s = base, s
        self.p, self.columns = base.p, base.columns

    @property
    def n(self):
        return self._base.n

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.p)

    def __len__(self) -> int:
        return len(self._base)

    def __repr__(self) -> str:
        return f"<RemoteScaled {self.n} x {self.p}: rows of {self._base!r} scaled by {self._s._sql[0]}>"

    # -- scales ------------------------------------------------------------
    @record
    def __mul__(self, s: Any) -> "RemoteScaled":
        return scaled(self, s, "*")

    __rmul__ = __mul__

    @record
    def __truediv__(self, s: Any) -> "RemoteScaled":
        return scaled(self, s, "/")

    def __neg__(self) -> "RemoteScaled":
        return scaled(self, -1.0, "*")

    def __pos__(self) -> "RemoteScaled":
        return self

    # -- products ----------------------------------------------------------
    def _weights(self, w: Any) -> RemoteColumn | None:
        """`weights` (a column or SQL expression of the table, or a column of the design) as a column of the
        design."""
        if w is None or isinstance(w, RemoteColumn):
            if w is not None:
                self._base._expr(w, "weights")  # (checks: a column of this design, one column)
                w = _double(w)
            return w
        # (as DOUBLE: a SQL condition or a BOOLEAN column is 0 or 1, and multiplies the scale)
        return RemoteColumn(self._base, ["CAST((%s) AS DOUBLE)" % self._base._expr(w, "weights")], (), vec=True)

    def _times(self, w: Any, power: int) -> RemoteColumn:
        """s^power w as a column of the design."""
        s = self._s * self._s if power == 2 else self._s
        w = self._weights(w)
        return s if w is None else s * w

    @record
    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None) -> np.ndarray:
        """X' diag(s^2 weights) X: p x p (``other`` and ``by``: as :meth:`RemoteDesign.crossprod`)."""
        from ._remote import _remote_gram_args

        _remote_gram_args(self, other, by)
        return self._base.crossprod(weights=self._times(weights, 2))

    @property
    def T(self) -> "RemoteScaledTransposed":
        """The transposed design: ``S.T @ y`` is X' diag(s) y."""
        return RemoteScaledTransposed(self)

    @record
    def sum(self, axis: int = 0, *, weights: Any = None) -> Any:
        """Column sums X' (s weights) (axis=0), or row sums (axis=1, unweighted): the lazy column ``s * D.sum(axis=1)``."""
        if _reduction_axis(axis, weights) == 1:
            return self._label(self._s * self._base.sum(axis=1), ".rowsum")
        return self._base._colsums(None, self._times(weights, 1), False)

    @record
    def mean(self, axis: int = 0, *, weights: Any = None) -> Any:
        """Column means: X' (s weights) over n, or over the sum of the weights (as for a scaled design in memory); row
        means (axis=1): a lazy column."""
        if _reduction_axis(axis, weights) == 1:
            return self._label(self._s * self._base.mean(axis=1), ".rowmean")
        out = self.sum(weights=weights)
        if weights is None:
            return out / self.n
        with np.errstate(invalid="ignore", divide="ignore"):
            return out / float(self._weights(weights).sum())

    @staticmethod
    def _label(col: RemoteColumn, label: str) -> RemoteColumn:
        col._label = [label] * col.k
        return col

    @record
    def __matmul__(self, B: Any) -> RemoteColumn:
        """``S @ b``: the lazy column ``s * (D @ b)``."""
        return self._label(self._s * (self._base @ B), ".fitted")

    def _remote_quad(self, V: Any) -> RemoteColumn:
        from ._remote_columns import quadratic_column

        return quadratic_column(self._base, V, self._s)

    def column(self, column: str) -> RemoteColumn:
        """A column of the remote data, or an expression of its columns (see :meth:`RemoteDesign.column`): a column
        of the unscaled design, whose rows are the same."""
        return self._base.column(column)

    def _statistic(self, stat: str, by: Any, w: Any):
        if by is not None:
            raise NotImplementedError("design_statistic(by=) is not available on a scaled remote design; scale "
                                      "within the statistic instead: weights=s * w.")
        s = self.mean(weights=w) if stat == "mean" else self.sum(weights=w)
        return s

    def filter(self, predicate: Any):
        raise NotImplementedError("filter() is not available on a scaled remote design: filter the design, then scale "
                                  "it (columns of the design do not carry over to the filtered one).")


class RemoteScaledTransposed:
    """X'S of a scaled remote design: ``S.T @ y``."""

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise _in_memory("np.asarray()")

    def __init__(self, design: RemoteScaled):
        self.design = design

    @property
    def shape(self) -> tuple[int, int]:
        return (self.design.p, self.design.n)

    @record
    def __matmul__(self, y: Any) -> np.ndarray:
        S = self.design
        if y is S:
            return S.crossprod()
        if isinstance(y, RemoteColumn):
            vec = y._vec
            ys = [y[:, j] for j in range(y.k)]
        else:
            vec = isinstance(y, str)
            ys = [y] if vec else list(y)
        if not ys:
            raise ValueError("`y` must name at least one column or SQL expression.")
        out = S._base._moments(ys, S._s, False)["xty"]
        return out[:, 0] if vec else out
