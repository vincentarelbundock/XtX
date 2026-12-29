"""Compressed queries of remote designs: the estimate, the cell scan and the products from the cells, through the core (R's remote_compress.R).

Rows with the same factor codes and the same values of the numeric variables give the same design row.  When the
remote data has few such cells (a design of factors and discrete numeric variables), one scan groups by every
factor of the design and every numeric variable and sums, per cell, the rows, the weights and the (weighted)
responses; the design of the cells is the core's (``cell_design``), and

    X'WX = Xc' diag(sum w) Xc,   X'Wy = Xc' (sum w y),   y'Wy = sum w y^2,

exactly, up to rounding.  The statements (the scan with its trial, the estimate) are the core's, as in R.

The mode is the option ``remote_compress`` of :func:`XtX.options` (R's ``xtx.remote_compress``), read when an
operation runs, unless the design has its own: ``compress`` in the ``materializer_params``, kept as
the attribute ``D.compress`` (None: the option).  ``False`` is the default. Explicit ``"auto"`` compresses by the rule of the
operation (see :func:`cap`) and gives up when the scan has more than ``min(n / 2, remote_compress_max)`` cells;
``True`` or ``"always"`` always compresses (unless every row is distinct); ``False`` or ``"never"`` never does.
A scan that gives up returns no cell: the cells are counted in the database (the core's trial), and the
ordinary scan follows.  The options ``remote_compress_ratio`` (None: unset) and ``remote_compress_max`` (1e6)
are R's ``xtx.remote_compress_ratio`` and ``xtx.remote_compress_max``.

Kata 0hc1.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _core, _options
from ._structure import kron_contrasts

_DOUBLE = ("FLOAT", "DOUBLE", "DECIMAL", "REAL", "BIGINT", "HUGEINT", "UINTEGER", "UBIGINT", "UHUGEINT")


def normalise(mode: Any) -> Any:
    """The mode of a design (`compress`) as "auto", True or False; None (the option `remote_compress`) as it is."""
    return None if mode is None else _options.compress_mode(mode, "compress")


def mode_of(D: Any) -> Any:
    """The mode of the products of D: its own, else the option `remote_compress`."""
    mode = normalise(getattr(D, "compress", None))
    mode = _options.get("remote_compress") if mode is None else mode
    if mode == "auto" and getattr(D._con, "dialect", "duckdb") != "duckdb":
        return False  # (the estimate and the grouping cost more there than they save)
    return mode


def attach(D: Any, table: str | None, compress: Any = None) -> None:
    """Set the mode and the table of a new remote design (for the estimate's sample)."""
    D.compress = normalise(compress)
    D._table = table


def _is_double(ty: str) -> bool:
    """Does R's DuckDB driver return the column as a double?"""
    return ty.split("(")[0] in _DOUBLE


def _base_table(D: Any) -> str | None:
    """The quoted table, when the rows are a table that has a rowid (R: `base_table`)."""
    if hasattr(D, "_base_table"):
        return D._base_table
    D._base_table = None
    t = getattr(D, "_table", None) if getattr(D._con, "dialect", "duckdb") == "duckdb" else None
    if t is not None:
        qt = _core.sql_quote(D._kw, [t])[0]
        try:
            D._con.execute(f"SELECT rowid FROM {qt} LIMIT 0")
            D._base_table = qt
        except Exception:
            pass
    return D._base_table


def _parts(D: Any) -> list[tuple]:
    """The parts that have columns, for the cells: (cols (0-based), S (variable ids), strides, M (sorted names), C).

    C (combined levels x columns) is the Kronecker product of the contrasts of the factors of the term, the
    first factor varying fastest, in the columns of the term; (index map, columns) when every factor has one.
    """
    if getattr(D, "_cparts", None) is not None:
        return D._cparts
    out = []
    Sv_, Mv_, st_, cnt_ = D._desc[8:12]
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
    D._cparts = out
    return out


def cells(D: Any) -> tuple[list[int], list[str]]:
    """The keys of the cells of the scan: S, the factors of the design (every sum is within their combined
    levels), and `by`, the numeric columns of the base query (R: xtx_sql_cells())."""
    S = sorted({j for p in _parts(D) for j in p[1]})
    by: list[str] = []
    for p in _parts(D):
        for m in p[3]:
            if m not in by:
                by.append(m)
    return S, by


def _numeric(D: Any) -> int:
    """The number of distinct numeric columns of the products (R: xtx_compress_numeric())."""
    return len({"*".join(p[3]) for p in _parts(D) if p[3]})


def _keys(D: Any) -> list[str]:
    """The input columns of the design (not those of the response alone), in the order of the variables."""
    ids = sorted({D._ids[c.var] for t in D._structure.terms for c in t.components})
    out: list[str] = []
    for j in ids:
        v = D._vars[j - 1]
        if v.kind == "factor":
            cols = [v.col]
        else:
            cols = v.inputs  # (the columns the translation read)
        for c in cols:
            if c not in out:
                out.append(c)
    return out


def _estimate(D: Any, keys: list[str], group: list[str]) -> tuple[float, float]:
    """(est, rows): the estimated number of patterns (Inf for continuous keys) and the number of rows."""
    from . import _explain

    if _explain.previewing.get():
        raise _explain.Pending()
    n = float(D.n)
    dbl = [k for k in keys if _is_double(D._types[k])]
    sample, patterns = _core.sql_estimate(D._kw, D._source, _base_table(D), n, dbl, D._filter, list(keys), list(group))
    if dbl:
        res = D._query(sample)
        m = float(res["n"].iloc[0])
        dd = [float(res[f"d{j + 1}"].iloc[0]) for j in range(len(dbl))]
        if m > 0 and any(d > _core.SAMPLE_RATIO * m for d in dd):
            return (math.inf, n)
    res = D._query(patterns)
    return (float(res["est"].iloc[0]), float(res["n"].iloc[0]))


def _ok(e: tuple[float, float], ratio: float) -> bool:
    return _core.compress_ok(*e, ratio, _options.get("remote_compress_max"))


def _worth(D: Any, keys: list[str], group: list[str], ratio: float) -> bool:
    """Is compression worth it?  The estimate is asked once for the rows of a design and a set of keys; the
    operations differ only in `ratio` (R: xtx_compress_worth())."""
    cache = D.__dict__.setdefault("_worth_cache", {})
    ck = (D._filter, tuple(keys), tuple(group))
    if ck not in cache:
        cache[ck] = _estimate(D, keys, group)
    return _ok(cache[ck], ratio)


def _bounded(D: Any, group: list[str], ratio: float) -> bool:
    """Do the levels alone show that compression pays, with no query?  (No numeric column and no other key.)"""
    if group:
        return False
    S, by = cells(D)
    if by:
        return False
    ncell = 1.0
    for j in S:
        ncell *= max(1, len(D._vars[j - 1].levels))
    return _ok((ncell, float(D.n)), ratio)


def cap(D: Any, op: str, group: list[str] | None = None) -> float | None:
    """The cap on the number of cells of compressed products of D, or None when they are not compressed (R:
    xtx_compress_cap()).  `op`: "products" (crossprod, X'y) or "colsums", for the rule of "auto"."""
    mode = mode_of(D)
    group = list(group or [])
    if mode is False:
        return None
    if mode is True:
        D._layout  # a level query may also supply the row count
        return float(D.n) if D.n >= 2 else None
    user = _options.get("remote_compress_ratio")
    params = (math.inf if user is None else user, _options.get("remote_compress_max"))
    # Check structural eligibility before asking for the (possibly deferred) count.
    plan = _core.compress_plan(op, math.inf, *params)
    if plan is None or _numeric(D) < plan[0]:
        return None
    plan = _core.compress_plan(op, float(D.n), *params)
    if plan is None:
        return None
    _, ratio, limit = plan
    keys = _keys(D)
    if (keys or group) and not _bounded(D, group, ratio) and not _worth(D, keys, group, ratio):
        return None
    return limit


def _limit(D: Any, cp: float) -> float:
    """The most cells a trial may have: at most the cap, and fewer than the rows (R: xtx_sql_limit())."""
    return _core.scan_limit(D.n, cp)


def cell_design(D: Any, df: Any) -> np.ndarray | None:
    """The design of the cells (the rows of the result `df` of the scan), or None when the trial failed: more
    cells than the limit, or none (the scan returned none of them)."""
    G = len(df)
    if G == 0:
        return None
    parts = []
    for cols, S, strides, M, C in _parts(D):
        _, codes = D._cells(df, S)
        parts.append((cols, codes, strides, [np.ascontiguousarray(df[m].to_numpy(dtype=np.float64)) for m in M], C))
    return _core.cell_design(G, D.p, parts)


def _scan(D: Any, op: str, req: tuple, cp: float):
    """Run the compressed scan; returns (base, roles, get, X, res) with the design of the cells, or None."""
    result = D._scan(op, req, compressed=True)
    if result is None:
        return None
    base, roles, sets, get = result
    res = next(get(i)[0] for i, r in enumerate(roles) if r[0] == 1)
    if len(res) > _limit(D, cp):
        return None
    X = cell_design(D, res)
    if X is None:
        return None
    return base, roles, get, X, res


def _row_overflow(X: np.ndarray, mw: np.ndarray | None, mcy: list, gram: bool = True) -> bool:
    """Can a row's product overflow where its cell's sum does not (opposite infinities cancel in no sum, a cell's
    sum of weights can be finite where w x is not)?  A bound per cell from its largest |w| (mw) and largest
    |weighted response| (mcy), with the largest entry of the cell's row of X: w x x (gram) or w x (column sums),
    and w y x.  A NaN bound (a NaN in the data) leaves the result to the cells, which carry it."""
    if X.shape[0] == 0 or (mw is None and all(m is None for m in mcy)):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        mx = np.abs(X).max(axis=1) if X.shape[1] else np.zeros(X.shape[0])
        if mw is not None and np.isinf((mw * mx) * mx if gram else mw * mx).any():
            return True
        return any(m is not None and np.isinf(m * mx).any() for m in mcy)


def moments(D: Any, ys: list[str], w: str | None, gram: bool, response_gram: bool,
            scale: str | None = None) -> dict | None:
    """X'WX, X'WY, Y'WY, the rows and the sum of the weights from the cells, or None when compression does not
    apply (or the scan gave up): the caller then does the ordinary scan (R: xtx_sql_moments(), `cap`)."""
    cp = cap(D, "products")
    if cp is None:
        return None
    r = _scan(D, "moments", (ys, w, None, gram, False, cp, response_gram, scale), cp)
    if r is None:
        return None
    _, roles, get, X, res = r
    K = len(ys)
    n = sw = 0.0
    sw_cells = None
    cy = [None] * K
    yty = np.zeros((K, K)) if response_gram and K else None
    ymiss = [False] * K
    naw = False
    mw, mcy = None, [None] * K
    for i, (role, a, b) in enumerate(roles):
        _, m = get(i)
        if role == 1:
            n = m.sum()
        elif role == 2:
            sw, sw_cells = m.sum(), m
        elif role == 3:
            naw = m.sum() > 0
        elif role == 4:
            ymiss[a - 1] = m.sum() > 0
        elif role == 6:
            cy[a - 1] = m
        elif role == 9:
            yty[a - 1, b - 1] = yty[b - 1, a - 1] = m.sum()
        elif role == 11:
            mw = m
        elif role == 12:
            mcy[a - 1] = m
    # (a cell's sum of weights, or of weighted responses, that overflows where the rows' products need not, or a
    # row's product that overflows where the cell's sum does not: the ordinary scan, which multiplies each row's
    # columns before summing)
    if (gram and np.isinf(sw_cells).any()) or any(np.isinf(m).any() for m in cy if m is not None):
        return None
    if _row_overflow(X, mw if gram else None, mcy):
        return None
    xtx = xty = None
    if gram:
        # A tiny or overflowing intermediate can still contribute to a
        # finite product. The ordinary scan scales such products safely.
        with np.errstate(under="ignore", over="ignore", invalid="ignore"):
            WX = sw_cells[:, None] * X
        if mw is not None and (np.isinf(WX).any() or np.any(
                (np.abs(WX) < np.finfo(float).tiny) & (sw_cells[:, None] != 0) & (X != 0))):
            return None
        A = X.T @ WX
        xtx = np.triu(A) + np.triu(A, 1).T  # (crossprod of R is exactly symmetric)
    if K:
        xty = X.T @ np.column_stack(cy)
    D._paths = (0, 0)
    xtx, xty, yty = _core.remote_na(xtx, xty, yty, [], [int(v) for v in ymiss], bool(naw), D.p, K)
    out = {"xtx": xtx, "xty": xty, "yty": yty, "n": n, "sumw": float("nan") if naw else sw,
               "ymiss": ymiss}
    return out


def group_sums(ug: Any, df: Any, m: np.ndarray) -> np.ndarray:
    """The sums of `m` within the groups `ug`, by the __xtx_g column of `df`."""
    out = np.zeros(len(ug))
    np.add.at(out, ug.get_indexer(df["__xtx_g"]), m)
    return out


def colsums(D: Any, g: str | None, w: str | None, mean: bool):
    """Column sums (or means) from the cells, or None when compression does not apply: the same result as
    RemoteDesign._colsums (R: xtx_sql_colsums(), `cap`)."""
    cp = cap(D, "colsums", [g] if g is not None else [])
    if cp is None:
        return None
    r = _scan(D, "colsums", (g, w, cp), cp)
    if r is None:
        return None
    base, roles, get, X, res = r
    grouped = g is not None
    wna, wc, nm, mw = None, None, None, None
    for i, (role, a, b) in enumerate(roles):
        if role == 1:
            nm = get(i)[1]
        elif role == 3:
            wna = get(i)
        elif role == 10:
            wc = get(i)[1]
        elif role == 11:
            mw = get(i)[1]
    if wc is not None and np.isinf(wc).any():  # (as in moments: the ordinary scan)
        return None
    if mw is not None and _row_overflow(X, mw, [], gram=False):
        return None
    if not grouped:
        out = _core.cell_colsums(X, wc, 0, None)
        out = _core.remote_na_gsum(out.reshape(1, -1), [], None, wna is not None and wna[1].sum() > 0)[0]
        if mean:
            out = out / (D._weight_total(base, w) if w is not None else float(D.n))
        D._paths = (0, 0)
        return out
    if res["__xtx_g"].isna().any():
        raise ValueError("`by` has missing values.")
    from ._optional import pd

    ug = pd.Index(sorted(res["__xtx_g"].unique()))
    G = len(ug)
    idx = np.ascontiguousarray(ug.get_indexer(res["__xtx_g"]).astype(np.int32))
    out = _core.cell_colsums(X, wc, G, idx)
    if wna is not None:  # (a missing weight makes the sums of its group missing)
        out[group_sums(ug, *wna) > 0] = np.nan
    if mean:
        if w is None:
            den = np.zeros(G)
            np.add.at(den, idx, nm)
        else:
            den = D._weight_total(base, w, ug)
        out = out / den[:, None]
    D._paths = (0, 0)
    return ug, out
