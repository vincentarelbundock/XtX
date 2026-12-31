"""Explicit cell totals for DuckDB designs."""

import numpy as np

from . import _core, _options
from ._numpy import unwrap
from ._remote import RemoteDesign
from ._remote_columns import RemoteColumn
from ._structure import kron_contrasts


def _parts(D):
    """The parts that have columns, for the cells: (cols (0-based), S (variable ids), strides, M (sorted names), C).

    C (combined levels x columns) is the Kronecker product of the contrasts of the factors of the term, the
    first factor varying fastest, in the columns of the term; (index map, columns) when every factor has one.
    """
    out = []
    Sv_, Mv_, st_ = D._desc[7:10]
    for k, t in enumerate(D._structure.terms):
        if t.count == 0:
            continue
        fac = [c for c in t.components if c.kind == "f"]
        if len(fac) == 1 and fac[0].cmap is None:
            C = np.asfortranarray(fac[0].contrast, dtype=np.float64)  # (its contrast itself, not a copy)
        else:
            C = kron_contrasts(fac)
        out.append((list(range(t.off, t.off + t.count)), list(Sv_[k]), [float(s) for s in st_[k]],
                    sorted(Mv_[k]), C))
    return out


def _cell_design(D, df):
    """The design of the cells (the rows of the result `df` of the scan)."""
    parts = []
    for cols, S, strides, M, C in _parts(D):
        codes = [D._codes(j, df[f"__xtx_c{j}"]) for j in S]
        parts.append((cols, codes, strides, [np.ascontiguousarray(df[m].to_numpy(dtype=np.float64)) for m in M], C))
    return _core.cell_design(len(df), D.p, parts)


def design_cells(D, *, by=None, **columns):
    """Group a DuckDB design by its predictor values and sum named columns.

    Parameters
    ----------
    D : RemoteDesign
        An unscaled DuckDB design. Use this when many rows share the
        same predictors and the dense matrix of distinct patterns fits
        in memory. Each factor and numeric variable contributes a key.
    by : str, optional
        Source column name to include in the grouping, such as a cluster.
    **columns : RemoteColumn
        Named scalar expressions over rows of D, such as ``y=D.column("y")``.
        Supply the product itself to sum a product over the original rows.

    Returns
    -------
    dict
        ``X`` is a dense matrix with one row per cell. The vectors ``n``
        and ``totals[name]`` give the row counts and requested sums in
        matching order. ``by`` holds the group value per cell or ``None``.
        Cell order is unspecified.

    Notes
    -----
    After resolving the design layout, one grouped query computes all
    totals. Missing operands, missing group values, non-finite results,
    empty designs and more than ``remote_compress_max`` cells are errors.

    Examples
    --------
    Compute least squares from two distinct predictor values.

    >>> import duckdb, numpy as np, XtX
    >>> from formulaic import model_matrix
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE data(x DOUBLE, y DOUBLE)")
    >>> _ = con.execute("INSERT INTO data VALUES (0, 1), (0, 3), (1, 5)")
    >>> D = model_matrix("~ x", con.table("data"), materializer=XtX.FormulaicMaterializer)
    >>> y = D.column("y")
    >>> cells = XtX.design_cells(D, y=y, yy=y * y)
    >>> X, n, totals = cells["X"], cells["n"], cells["totals"]
    >>> gram = X.T @ (n[:, None] * X)
    >>> rhs = X.T @ totals["y"]
    >>> np.linalg.solve(gram, rhs).round(6).tolist()
    [2.0, 3.0]
    >>> con.close()
    """
    D = unwrap(D)
    if not isinstance(D, RemoteDesign) or not D._duckdb:
        raise TypeError("design_cells requires an unscaled DuckDB design.")
    if by is not None and (not isinstance(by, str) or by not in D._types):
        raise ValueError("by must name a column of the DuckDB source.")
    inputs = []
    for name, x in columns.items():
        if not isinstance(x, RemoteColumn) or x._design is not D or not x._vec or x._nodes:
            raise TypeError(f"{name!r} must be a single remote column of this design without joins.")
        inputs.append(x._sql[0])
    limit = _options.get("remote_compress_max")
    if not np.isfinite(limit) or limit < 1 or int(limit) != limit:
        raise ValueError("remote_compress_max must be a positive finite integer.")

    # Only variables used by design terms contribute keys. A two-sided
    # formula can also carry the response in D._vars for the row filter.
    ids = sorted(set(D._ids.values()))
    keys = []
    for j in ids:
        v = D._vars[j - 1]
        if v.kind == "factor":
            key, conv = D._group_key(v.col)
            keys.append(key if conv is None else _core.sql_text("fn", "text", [key]))
        else:
            keys.append(v.sql)
    if by is not None:
        key, convert = D._group_key(by)
        keys.append(key if convert is None else _core.sql_text("fn", "text", [key]))

    # SUM ignores NULL. Count nonmissing values in the same query.
    positions = list(range(1, len(inputs) + 1))
    df = D._query(_core.sql_text(
        "cell_sums", f"({D._source})", D._filter, keys, inputs,
        [1] * len(inputs), positions, positions, int(limit) + 1))
    if len(df) > limit:
        raise ValueError("Too many cells for remote_compress_max.")
    n = df["n"].to_numpy()
    if not n.sum():
        raise ValueError("Cannot compress an empty design.")
    totals = {}
    for i, name in enumerate(columns, 1):
        if (df[f"valid{i}"] != n).any():
            raise ValueError(f"Column {name!r} contains missing values.")
        totals[name] = df[f"m{i}"].to_numpy(dtype=float)
        if not np.isfinite(totals[name]).all():
            raise ValueError(f"Column {name!r} has non-finite cell totals.")
    groups = None
    if by is not None:
        col = df[f"k{len(keys)}"]
        if col.isna().any():
            raise ValueError(f"Grouping column {by!r} contains missing values.")
        groups = col.to_numpy() if convert is None else np.array([convert(x) for x in col], dtype=object)

    for i, j in enumerate(ids, 1):
        col = df[f"k{i}"]
        v = D._vars[j - 1]
        if v.kind == "factor":
            if col.isna().any():
                raise ValueError("Cannot compress missing factor levels.")
            labels = col.astype(str)
            df[f"__xtx_c{j}"] = labels.str.lower() if col.dtype.kind == "b" else labels
        else:
            df[_core.sql_vnames([j], [1], [1])[0]] = col
    X = _cell_design(D, df)
    if not np.isfinite(X).all():
        raise ValueError("Cannot compress non-finite predictors.")
    D._remember_n(int(n.sum()))
    return dict(X=X, n=n, totals=totals, by=groups)
