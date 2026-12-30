"""What :func:`XtX.qr` needs of a remote design: its moments, its responses and its shifted variables.

The factorization is that of designs in memory (``_qr.py``). Here are the steps that read the database instead of
arrays, as in R (``xtx_qr_remote()`` in r/R/qr.R). The rows stay in the database: only a sample of the numeric
variables is read, to choose the constants subtracted from them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from . import _core
from ._design import Design
from ._remote import RemoteDesign
from ._remote_columns import RemoteColumn, _merge_nodes
from ._remote_scaled import RemoteScaled, _double

_SAMPLE = 2000  # rows


def _base(x: Any) -> RemoteDesign:
    return x._base if isinstance(x, RemoteScaled) else x


def _on(D: RemoteDesign, col: RemoteColumn) -> RemoteColumn:
    """A column on another design of the same rows."""
    return RemoteColumn._raw(D, col._sql, col._nodes, col._vec, col._label, col._lgl)


def response(x: Any, y: Any) -> tuple[RemoteColumn, bool]:
    """The responses `y` as a matrix column of doubles, and whether `y` is a single one. As in ``D.T @ y``: a column
    of the table or SQL text, a column of the design, or a list of them."""
    D = _base(x)
    items = list(y) if isinstance(y, (list, tuple)) else [y]
    sql: list = []
    nodes: tuple = ()
    for e in items:
        if isinstance(e, RemoteColumn):
            for j in range(e.k):
                D._expr(e[:, j], "y")  # (checks the design)
            sql += e._sql
            nodes = _merge_nodes(nodes, e._nodes)
        elif isinstance(e, str):
            sql.append(D._expr(e, "y"))
        else:
            raise TypeError("For a remote design, `y` must be a column of its table or a SQL expression (a string), a "
                            "column of the design, or a list of them: an array has a value per row, and remote rows "
                            "have no order.")
    if not sql:
        raise ValueError("`y` must name at least one column or SQL expression.")
    vec = y._vec if isinstance(y, RemoteColumn) else isinstance(y, str)
    return _double(RemoteColumn._raw(D, sql, nodes, False)), vec


def same(a: RemoteColumn, b: RemoteColumn) -> bool:
    """Do two columns of one design have the same values?"""
    return a._sql == b._sql and {nd.id for nd in a._nodes} == {nd.id for nd in b._nodes}


def label(col: RemoteColumn, name: str) -> RemoteColumn:
    """`col` with the names of its values: `name`, or `name`1, `name`2, ... for several columns."""
    col._label = [name] if col.k == 1 else [f"{name}{j + 1}" for j in range(col.k)]
    return col


def norms(Z: RemoteColumn) -> np.ndarray:
    """The Euclidean norms of the columns of Z, from one scan."""
    D = Z._design
    df = D._query(_core.sql_text("norms", Z._relation(" ".join(Z._sql)), D._filter, Z._sql))
    v = df.iloc[0].to_numpy(dtype=np.float64)
    # (the squares of a small column underflow: any positive value tells that it is not zero)
    return np.where(v[::2] > 0, np.sqrt(v[::2]), v[1::2])


def moments(x: Any, Y: RemoteColumn | None) -> tuple[np.ndarray, np.ndarray | None]:
    """X'X and X'Y, from one scan."""
    D = _base(x)
    s = x._s if isinstance(x, RemoteScaled) else None
    ys = [] if Y is None else [_on(D, Y)[:, j] for j in range(Y.k)]
    out = D._moments(ys, None, True, response_gram=False, scale=s, wy=s if ys else None)
    return out["xtx"], out["xty"]


def remember_rows(x: Any, xs: Any) -> None:
    """The number of rows of x is that of the shifted design."""
    if _base(xs)._n is not None:
        _base(x)._remember_n(_base(xs)._n)


def xty(x: Any, Y: RemoteColumn | None, known: np.ndarray | None):
    """The function Z -> X'Z, when X'Y is known."""
    return lambda Z: known if known is not None and same(Y, Z) else x.T @ _on(_base(x), Z)


def mult(x: Any, xs: Any):
    """The function B -> X~ B of the shifted design, as columns of x."""
    return lambda B: _on(_base(x), xs @ B)


def centering(x: Any):
    """(T, the design X~ = X T with its numeric variables shifted), or None when no variable is to be shifted or no
    such T exists (as :func:`XtX._qr._centering`, but the constants come from a sample of the rows)."""
    D = _base(x)
    if "_centering" not in D.__dict__:  # (one sample for a design and its scaled copies)
        D._centering = _center(D)
    if D._centering is None:
        return None
    T, Ds = D._centering
    return T, Ds if x is D else RemoteScaled(Ds, _on(Ds, x._s))


def _center(D: RemoteDesign):
    from ._qr import _shift_matrix

    structure, variables, ids = D._layout
    numeric = sorted({ids[c.var]: c.var for t in structure.terms for c in t.components if c.kind == "n"}.items())
    if not numeric or not _core.center_rows(D.p):
        return None
    rows = D._query(_core.sql_text("rows", D._source, D._filter, [variables[i - 1].sql for i, _ in numeric],
                                   [f"v{i}" for i, _ in numeric], _SAMPLE)).to_numpy(dtype=np.float64)
    shift = {i: _core.center_shift(rows[:, j]) for j, (i, _) in enumerate(numeric)}
    shift = {i: a for i, a in shift.items() if a}
    if not shift:
        return None
    T = _shift_matrix(Design(structure=structure), {var: shift[i] for i, var in numeric if i in shift})
    if T is None:
        return None
    moved = [replace(v, sql=_core.sql_text("shift", v.sql, shift[i])) if i in shift else v
             for i, v in enumerate(variables, start=1)]
    out = RemoteDesign(D._con, D._source, D._types, lambda: (structure, moved, ids, D._n), D._filter, D._log, False)
    out._held = D._held
    return T, out
