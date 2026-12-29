"""Column reductions that need more than sums. Keep groups on their source."""
from __future__ import annotations

import numpy as np

from ._numpy import unwrap
from ._groups import Groups, GroupStatistics, _by_codes

_FREQUENCY_ERROR = "Frequency weights must be finite, nonnegative integers."


def statistic(x, stat, by=None, weights=None, *, constant=False):
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled
    from ._remote_columns import RemoteColumn

    x = unwrap(x)
    if weights is not None and stat not in ("var", "sd"):
        raise ValueError(f"'{stat}' does not accept weights.")
    if isinstance(x, (RemoteDesign, RemoteScaled, RemoteColumn)):
        return _remote(x, stat, by, weights, constant)
    return _local(x, stat, by, weights)


def _chunks(x):
    """Design combinations and column subsets support slicing instead of _fill_rows."""
    from . import _core, _ops

    if hasattr(x, "_fill_rows"):
        yield from _ops.dense_chunks(x)
    else:
        step = _core.block_rows(x.p)
        for i in range(0, x.n, step):
            j = min(i + step, x.n)
            yield i, j, x[i:j].to_numpy()


def _logical(a):
    # Keep NaN when a column's variation cannot be determined.
    return a if np.isnan(a).any() else a.astype(bool)


def _local(x, stat, by, weights):
    from ._design import Design, _as_weights, from_array
    from ._remote_groups import RemoteGroups

    if not isinstance(x, Design) and not hasattr(x, "_group_sums"):
        a = np.asarray(x)
        x = from_array(a[:, None] if a.ndim == 1 else x)
    w = _as_weights(weights, x.n)
    if w is not None and (not np.isfinite(w).all() or (w < 0).any() or (w != np.floor(w)).any()):
        raise ValueError(_FREQUENCY_ERROR)
    if isinstance(by, RemoteGroups):
        raise TypeError("A remote grouping cannot be used with in-memory columns.")
    if isinstance(by, Groups):
        by._check_design(x)
        codes, G, levels = by._sum_codes(), by.G, by.levels
    elif by is not None:
        codes, G, labels = _by_codes(by, x.n)
        levels = {"by": labels}
    else:
        codes, G, levels = None, 1, None

    def blocks():
        for i, j, a in _chunks(x):
            ix = np.zeros(j - i, dtype=np.intp) if codes is None else codes[i:j] - 1
            if w is None:
                yield ix, a, 1.0
            else:
                keep = w[i:j] > 0
                yield ix[keep], a[keep], w[i:j][keep, None]

    shape = (G, x.p)
    if stat == "nobs":
        out = np.zeros(shape, dtype=np.int64)
        for ix, a, _ in blocks():
            np.add.at(out, ix, ~np.isnan(a))
    else:
        lo = np.full(shape, np.inf)
        hi = np.full(shape, -np.inf)
        n = np.zeros(G)
        for ix, a, weight in blocks():
            np.add.at(n, ix, np.ravel(weight))
            if stat != "max":
                np.minimum.at(lo, ix, a)
            if stat != "min":
                np.maximum.at(hi, ix, a)
        if stat == "varying":
            known = ~np.isnan(lo) & (n[:, None] > 0)
            varies = np.any(known & (lo != hi), axis=0)
            return _logical(np.where(varies, 1, np.where(known.all(axis=0) & (n.sum() > 0), 0, np.nan)))
        if stat in ("min", "max"):
            out = lo if stat == "min" else hi
            out[n == 0] = np.nan
        else:
            # Shift first to preserve small differences even with a very large offset.
            center, out = np.zeros(shape), np.zeros(shape)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                origin = lo * 0.5 + hi * 0.5
                for ix, a, weight in blocks():
                    np.add.at(center, ix, (a - origin[ix]) * weight)
                center /= n[:, None]
                for ix, a, weight in blocks():
                    delta = (a - origin[ix]) - center[ix]
                    np.add.at(out, ix, weight * delta * delta)
                out /= (n - 1)[:, None]
                out[n < 2] = np.nan
                if stat == "sd":
                    np.sqrt(out, out=out)
    return out[0] if by is None else GroupStatistics(out, x.columns, levels)


def _query(stat, exprs, key, w, source, where, duckdb, constant=False):
    """Project once, then reduce. mean_sd shares one window with both outputs."""
    grouped = key is not None and not constant
    variance = stat in ("var", "sd", "mean_sd")
    cols = [f"x{j}" for j in range(len(exprs))]
    projection = [f"CAST(({e}) AS DOUBLE) AS {c}" for e, c in zip(exprs, cols)]
    if key is not None:
        projection.append(f"{key} AS __xtx_g")
    if w is not None:
        projection.append(f"CAST(({w}) AS DOUBLE) AS wt")
    if not projection:
        projection.append("1 AS row_present")
    rows = f"SELECT {', '.join(projection)} FROM {source} AS s WHERE {where}"
    if variance:
        window = "OVER (PARTITION BY __xtx_g)" if grouped else "OVER ()"
        means = []
        for c in cols:
            mean = (f"AVG({c}) {window}" if w is None else
                    f"SUM(CASE WHEN wt > 0 THEN wt * {c} END) {window} / NULLIF(SUM(wt) {window}, 0)")
            means.append(f"{mean} AS m{c}")
        if means:
            rows = f"SELECT d.*, {', '.join(means)} FROM ({rows}) AS d"
    items = ["__xtx_g"] if grouped else []
    means, results = [], []
    for c in cols:
        present = f"{c} IS NOT NULL AND NOT isnan({c})"
        if w is not None:
            present = (f"wt = 0 OR ({present})" if variance else
                       f"wt IS NOT NULL AND NOT isnan(wt) AND {present}")
        count = f"COUNT(*) FILTER (WHERE {present})" if duckdb else f"COUNT(CASE WHEN {present} THEN 1 END)"
        if stat == "nobs":
            results.append(count)
            continue
        if stat in ("sum", "mean"):
            # Weighted means divide after collection on engines whose SQL
            # division by zero would not preserve NumPy's infinities and NaN.
            total = f"SUM({c})" if w is None else f"SUM({c} * wt)"
            value = f"AVG({c})" if stat == "mean" and w is None else f"COALESCE({total}, 0)"
            results.append(f"CASE WHEN {count} = COUNT(*) THEN {value} END")
            continue
        if stat == "varying":
            value = "0" if constant else f"CASE WHEN MIN({c}) <> MAX({c}) THEN 1 ELSE 0 END"
        elif variance:
            # Correct the window mean's rounding error with the first moment
            # of deviations. Never subtract two large raw sums of squares.
            n = "COUNT(*)" if w is None else "SUM(wt)"
            d = f"({c} - m{c})"

            def total(term):
                return f"SUM({term})" if w is None else f"SUM(CASE WHEN wt > 0 THEN wt * {term} ELSE 0 END)"

            s = total(d)
            m2 = f"({total(f'{d} * {d}')} - {s} / NULLIF({n}, 0) * {s})"
            value = f"({m2} / NULLIF({n} - 1, 0))"
            value = f"CASE WHEN {value} < 0 THEN 0 ELSE {value} END"
            if stat != "var":
                value = f"SQRT({value})"
            value = f"CASE WHEN {n} > 1 THEN {value} END"
            if stat == "mean_sd":
                means.append(f"CASE WHEN {count} = COUNT(*) THEN MAX(m{c}) END")
        else:
            value = f"{stat.upper()}({c})"
        results.append(f"CASE WHEN {count} = COUNT(*) AND COUNT(*) > 0 THEN {value} END")
    items += [f"{v} AS v{j}" for j, v in enumerate(means + results)]
    items.append("COUNT(*) AS __xtx_n")
    if w is not None and stat == "mean":
        items.append("SUM(wt) AS __xtx_weights")
    if w is not None and variance:
        items.append("COUNT(*) - COUNT(CASE WHEN isfinite(wt) AND wt >= 0 AND wt = FLOOR(wt) "
                     "THEN 1 END) AS __xtx_invalid")
    if stat == "varying" and key is not None:
        items.append("COUNT(*) - COUNT(__xtx_g) AS __xtx_missing")
    sql = f"SELECT {', '.join(items)} FROM ({rows}) AS r"
    if grouped:
        sql += " GROUP BY __xtx_g"
        if stat == "varying":
            flags = [f"CASE WHEN MAX(v{j}) = 1 THEN 1 WHEN COUNT(v{j}) = COUNT(*) THEN MAX(v{j}) END AS v{j}"
                     for j in range(len(cols))]
            flags += ["SUM(__xtx_n) AS __xtx_n", "SUM(__xtx_missing) AS __xtx_missing"]
            sql = f"SELECT {', '.join(flags)} FROM ({sql}) AS flags"
    return sql


def _remote(x, stat, by, weights, constant):
    from ._graph import executing
    from ._remote_columns import RemoteColumn, design_columns, _nodes_used, _render_nodes
    from ._remote_dialects import DialectConnection
    from ._remote_groups import RemoteGroups, _Grouped, _metadata_from_rows

    if isinstance(x, RemoteColumn):
        z = x
        columns = z._label or [f"x{i}" for i in range(z.k)]
    else:
        z = design_columns(x)
        columns = x.columns
    D = z._design
    if stat in ("sum", "mean") and by is None and weights is None:
        return np.atleast_1d(getattr(z, stat)(axis=0))
    duckdb = not isinstance(D._con, DialectConnection)
    group = by if isinstance(by, RemoteGroups) else None
    if group is not None:
        group._check_design(D)
        if stat in ("sum", "mean") and (group.lazy or executing.get() is not None):
            # Use the same SQL grouping and shared lookup nodes as g.T @ z.
            from ._remote_groups import _grouped

            values = _grouped(group, [z[:, j] for j in range(z.k)], False, stat, weights)
            if values is not None:
                return GroupStatistics(values, columns, None)
        key, conv = group._sql_key()
    else:
        key, conv = (None, None) if by is None else D._group_key(by)
    with D._using(z, by, weights):
        w = None if weights is None else D._expr(weights, "weights")
        nodes = _nodes_used(D._extra, " ".join([*z._sql, key or "", w or ""]))
    lazy = (group is not None and stat != "varying" and weights is None and
            (group.lazy or executing.get() is not None))
    if key is not None and duckdb:
        missing = (f"({key}) IS NULL OR (typeof({key}) IN ('FLOAT','DOUBLE') "
                   f"AND isnan(TRY_CAST(({key}) AS DOUBLE)))")
        if lazy:
            key = f"CASE WHEN {missing} THEN error('group key has missing values') ELSE ({key}) END"
        elif stat == "varying":
            key = f"CASE WHEN {missing} THEN NULL ELSE ({key}) END"
    if not duckdb and group is not None and (lazy or stat == "varying"):
        group._metadata  # validate keys before a lookup or a reduction that discards them

    def query(source):
        return _query(stat, z._sql, key, w, source, D._filter, duckdb, constant)

    if lazy:
        values = _Grouped(group, query, z.k, False, stat, nodes, (key, z._sql))
        return GroupStatistics(values, columns, None)

    source = _render_nodes(D._source, nodes, query("") if duckdb else None)
    df = D._query(query(f"({source})"))
    if "__xtx_invalid" in df and df["__xtx_invalid"].sum():
        raise ValueError(_FREQUENCY_ERROR)
    D._remember_n(df["__xtx_n"].sum())
    values = df[[f"v{j}" for j in range(z.k)]].to_numpy(dtype=float, na_value=np.nan)
    if "__xtx_weights" in df:
        with np.errstate(invalid="ignore", divide="ignore"):
            values = values / df["__xtx_weights"].to_numpy(dtype=float, na_value=np.nan)[:, None]
    if stat == "varying":
        if key is not None and df["__xtx_missing"].sum():
            raise ValueError("`by` has missing values.")
        return _logical(values[0])
    if stat == "nobs":
        values = values.astype(np.int64)
    if key is None:
        return values[0]
    labels, counts = _metadata_from_rows(df, group.key if group is not None else "by", conv)
    if group is not None:
        if "_metadata" not in group.__dict__:
            group._metadata = labels, counts
        pos = group._positions(df["__xtx_g"].to_numpy())
        levels = group.levels
    else:
        pos = labels.get_indexer(df["__xtx_g"])
        levels = {"by": labels.to_numpy()}
    return GroupStatistics(values[np.argsort(pos)], columns, levels)
