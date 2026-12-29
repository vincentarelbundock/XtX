"""Column-wise arithmetic on local and remote designs."""

from __future__ import annotations

import operator

import numpy as np

from ._graph import record
from ._numpy import unwrap


@record
def design_sweep(x, stats, op="-"):
    """Apply one number to each column of a design or matrix.

    Column j becomes ``x[:, j] op stats[j]``. The columns include the
    intercept, indicators and interactions. Use a shift of zero or a scale
    of one to leave a column unchanged.

    Parameters
    ----------
    x : design, array_like or RemoteColumn
        A design, numeric matrix or remote columns.
    stats : array_like
        One number per column, in column order. Inside ``design_fuse()``
        these numbers may be a deferred result such as ``D.mean()``.
    op : {"-", "+", "*", "/"}, default "-"
        Arithmetic operation.

    Returns
    -------
    numpy.ndarray or RemoteColumn
        A dense array in memory. Remote expressions are evaluated in SQL
        when the result is used.

    Examples
    --------
    >>> import XtX
    >>> import numpy as np
    >>> D = XtX.from_array(np.array([[1., 4.], [3., 8.]]))
    >>> with XtX.design_fuse() as out:
    ...     centered = XtX.design_sweep(D, D.mean())
    ...     scaled = XtX.design_sweep(centered, [1, 2], "/")
    ...     out.output(gram=scaled.T @ scaled)
    >>> out["gram"]
    array([[2., 2.],
           [2., 2.]])
    """
    from ._remote import _sql_double
    from ._remote_columns import RemoteColumn, _is_design, design_columns

    ops = {"-": operator.sub, "+": operator.add, "*": operator.mul, "/": operator.truediv}
    if not isinstance(op, str) or op not in ops:
        raise ValueError("`op` must be one of '-', '+', '*' or '/'.")
    x, stats = unwrap(x), unwrap(stats)
    if isinstance(stats, RemoteColumn) or _is_design(stats):
        raise TypeError("`stats` must be a local numeric vector.")
    stats = np.asarray(stats)
    if stats.ndim > 1 or stats.dtype.kind not in "iuf":
        raise ValueError("`stats` must be a numeric vector.")
    stats = stats.astype(float, copy=False).reshape(-1)
    if _is_design(x):
        x = design_columns(x)
    if isinstance(x, RemoteColumn):
        p = x.k
    else:
        x = np.asarray(x)
        if x.ndim != 2 or x.dtype.kind not in "iuf":
            raise ValueError("`x` must be a design, numeric matrix or remote columns.")
        p = x.shape[1]
    if len(stats) != p:
        raise ValueError(f"`stats` must have one value per column ({p}).")
    if isinstance(x, RemoteColumn):
        if not p:
            return x
        stats = RemoteColumn(x._design, [_sql_double(v) for v in stats], vec=x._vec)
    return ops[op](x, stats)
