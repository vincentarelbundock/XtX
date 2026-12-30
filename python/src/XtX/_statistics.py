"""Column reductions that need more than sums. Keep groups on their source."""
from __future__ import annotations

import numpy as np

from . import _core
from ._numpy import unwrap
from ._groups import Groups, GroupStatistics, _by_codes, _na_msg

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
    from . import _ops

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


def _remote(x, stat, by, weights, constant):
    from ._graph import executing
    from ._remote_columns import RemoteColumn, design_columns, _nodes_used, _render_nodes
    from ._remote_dialects import DialectConnection
    from ._remote_groups import RemoteGroups, _Grouped, _metadata_from_rows, _reduce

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
        key = group._sql_key()
    else:
        key = None if by is None else D._group_key(by)
    name = by if isinstance(by, str) else getattr(group, "key", "by")
    with D._using(z, by, weights):
        w = None if weights is None else D._expr(weights, "weights")
        nodes = _nodes_used(D._extra, " ".join([*z._sql, key[0] if key else "", w or ""]))
    lazy = (group is not None and stat != "varying" and weights is None and
            (group.lazy or executing.get() is not None))
    if lazy:
        if not duckdb:
            group._metadata  # validate the keys before a lookup discards them
        return GroupStatistics(_Grouped(group, z._sql, False, stat, nodes), columns, None)

    def query(source):
        return _reduce(D, stat, source, [key] if key else [], z._sql, w, constant=constant)

    source = _render_nodes(D._source, nodes, query("") if duckdb else None)
    df = D._query(query(f"({source})"))
    if "bad_weight" in df and df["bad_weight"].sum():
        raise ValueError(_FREQUENCY_ERROR)
    D._remember_n(df["n"].sum())
    values = df[[f"v{j + 1}" for j in range(z.k)]].to_numpy(dtype=float, na_value=np.nan)
    if "sw" in df:
        with np.errstate(invalid="ignore", divide="ignore"):
            values = values / df["sw"].to_numpy(dtype=float, na_value=np.nan)[:, None]
    if stat == "varying":
        if key is not None and df["bad_key"].sum():
            raise ValueError(_na_msg(name))
        return _logical(values[0])
    if stat == "nobs":
        values = values.astype(np.int64)
    if key is None:
        return values[0]
    labels, counts = _metadata_from_rows(df, name, key[1], declared=group is not None)
    if group is not None:
        if "_metadata" not in group.__dict__:
            group._metadata = labels, counts
        pos = group._positions(df["k1"].to_numpy())
        levels = group.levels
    else:
        pos = labels.get_indexer(df["k1"])
        levels = {"by": labels.to_numpy()}
    return GroupStatistics(values[np.argsort(pos)], columns, levels)
