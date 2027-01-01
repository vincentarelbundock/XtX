"""Column reductions that need more than sums. Keep groups on their source."""
from __future__ import annotations

import numpy as np

from . import _core
from ._numpy import unwrap
from ._options import n_threads
from ._groups import GroupStatistics, _check_orders, _local_partition, _na_msg, _row_orders

_FREQUENCY_ERROR = "Frequency weights must be finite, nonnegative integers."


def statistic(x, stat, by=None, weights=None):
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled
    from ._remote_columns import RemoteColumn

    x = unwrap(x)
    if weights is not None and stat not in ("var", "sd"):
        raise ValueError(f"'{stat}' does not accept weights.")
    if isinstance(x, (RemoteDesign, RemoteScaled, RemoteColumn)):
        return _remote(x, stat, by, weights)
    return _local(x, stat, by, weights)


def _chunks(x):
    """Design combinations and column subsets support slicing instead of _fill_rows."""
    from . import _ops

    if hasattr(x, "_fill_rows"):
        yield from _ops.dense_chunks(x)
    else:
        # Gathering selected columns also gathers their parent buffers.
        step = _core.block_rows(max(x.p, getattr(x, "_parent", x).p))
        for i in range(0, x.n, step):
            j = min(i + step, x.n)
            yield i, j, x[i:j].to_numpy()


def _logical(a):
    # Keep NaN when a column's variation cannot be determined.
    return a if np.isnan(a).any() else a.astype(bool)


def _stream(x, stat, codes, G, w, threads):
    # The reduction state is proportional to groups times columns. Row
    # chunks bound conversion separately. One column is the minimum state.
    width = max(1, _core.stat_width(stat, G, x.n, x.p, threads))
    cache = stat in ("var", "sd") and x.n <= _core.block_rows(x.p)
    blocks = tuple(_chunks(x)) if cache else None

    def panel(start, stop):
        state = _core.stat_new(stat, G, stop - start, threads)
        out = None
        while out is None:
            for i, j, a in blocks if blocks is not None else _chunks(x):
                _core.stat_add(state, j - i, None if codes is None else codes[i:j],
                               a[:, start:stop], None if w is None else w[i:j])
            out = _core.stat_next(state)
        return out

    if width >= x.p:
        return panel(0, x.p)
    out = np.empty((G, x.p), order="F")
    for start in range(0, x.p, width):
        stop = min(start + width, x.p)
        out[:, start:stop] = panel(start, stop)
    return out


def _local(x, stat, by, weights):
    from ._design import Design, _as_weights, from_array
    from ._remote_groups import RemoteGroups

    # Both observations and weights can lose labels during conversion.
    orders = _row_orders(x) + _row_orders(weights) if by is not None or weights is not None else ()
    if np.ndim(x) == 1:
        x = np.asanyarray(x)[:, None]
    # A plain numeric buffer only needs to live through this operation.
    # Convert its dtype or strides one panel at a time in stat_add.
    if type(x) is np.ndarray and x.ndim == 2 and x.dtype.kind in "biuf" and np.can_cast(x.dtype, np.float64):
        x = Design(dense=x.view())
    else:
        x = from_array(x)
    if isinstance(by, RemoteGroups):
        raise TypeError("A remote grouping cannot be used with in-memory columns.")
    if by is not None:
        codes, G, levels, _ = _local_partition(by, x, orders)
    else:
        _check_orders(orders, x.n)
        codes, G, levels = None, 1, None

    w = _as_weights(weights, x.n)
    if w is not None and (not np.isfinite(w).all() or (w < 0).any() or (w != np.floor(w)).any()):
        raise ValueError(_FREQUENCY_ERROR)
    out = None
    threads = n_threads()
    moments = stat in ("var", "sd")
    if isinstance(x, Design):
        matrix = x._matrix_view()
        if (type(matrix) is np.ndarray and matrix.dtype == np.float64 and matrix.size
                and matrix.flags.f_contiguous and matrix.flags.aligned and (w is None or w.flags.aligned)):
            if matrix.shape != x.shape:
                raise ValueError("The stored matrix no longer matches the design dimensions.")
            # Private descriptors share the numerical buffers across all passes.
            out = _core.stat_dense(matrix.view(), stat, codes, G, None if w is None else w.view(), threads)
        elif (moments and w is None and x._scale is None and x._structure is not None
              and not x._structure.numeric_only and x._verdict()):
            out = _core.stat_design(x._core_design(), stat, codes, G, threads)
    if out is None:
        out = _stream(x, stat, codes, G, w, threads)
    if stat == "varying":
        return _logical(np.where((out == 1).any(axis=0), 1, out.sum(axis=0) if x.n else np.nan))
    if stat == "nobs":
        out = out.astype(np.int64)
    return out[0] if by is None else GroupStatistics(out, x.columns, levels)


def _remote(x, stat, by, weights):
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
        if stat in ("sum", "mean") and group.lazy:
            # Use the same SQL grouping and shared lookup nodes as g.T @ z.
            from ._remote_groups import _grouped

            values = _grouped(group, [z[:, j] for j in range(z.k)], False, stat, weights)
            if values is not None:
                return GroupStatistics(values, columns, None)
        key = group._sql_key()
    else:
        key = None if by is None else D._group_key(by)
    name = by if isinstance(by, str) else getattr(group, "key", "by")
    nodes = D._nodes(z, by, weights)
    w = None if weights is None else D._expr(weights, "weights")
    nodes = _nodes_used(nodes, " ".join([*z._sql, key[0] if key else "", w or ""]))
    lazy = group is not None and stat != "varying" and weights is None and group.lazy
    if lazy:
        if not duckdb:
            group._metadata  # validate the keys before a lookup discards them
        return GroupStatistics(_Grouped(group, z._sql, False, stat, nodes), columns, None)

    def query(source):
        return _reduce(D, stat, source, [key] if key else [], z._sql, w)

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
