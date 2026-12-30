"""Sparse products of weighted cross-tabulations inside design_fuse()."""

from dataclasses import dataclass
import operator

import numpy as np

from . import _core
from ._graph import _Node, _missing
from ._numpy import unwrap


@dataclass(eq=False)
class WeightedGroups:
    group: object
    weights: object


def _pending(node, fun):
    return isinstance(node, _Node) and node.fun is fun and node.value is _missing


def divide(x, d):
    """Scale only stored cells, dividing directly even for tiny nonzero d."""
    from scipy.sparse import issparse

    if issparse(x) and isinstance(d, np.ndarray) and d.shape == (x.shape[0], 1):
        if np.any(~np.isfinite(d) | (d == 0)):
            raise ValueError("Group weight totals must be finite and nonzero.")
        result = x.tocoo(copy=True)
        result.data = result.data / d[result.row, 0]
        return result.tocsr()
    return x / d


def product(graph, left, ratio):
    """Recognize N.T @ (N / d[:, None]) or N.T @ (b / d[:, None])."""
    from ._remote_columns import RemoteColumn
    from ._remote_groups import RemoteGroups, RemoteGroupsT
    from ._remote_dialects import DialectConnection

    if not _pending(left, operator.matmul) or not _pending(ratio, divide):
        return None
    gt, weighted = left.args
    if not isinstance(gt, RemoteGroupsT) or not _pending(weighted, operator.mul):
        return None
    g = gt.groups
    w, h = weighted.args
    if (not isinstance(h, RemoteGroups) or h.design is not g.design
            or not isinstance(w, RemoteColumn) or w._design is not g.design or not w._vec
            or isinstance(g.design._con, DialectConnection) or w._nodes or not _core.sql_repeatable(w._sql[0])):
        return None
    numerator, expanded = ratio.args
    if not _pending(expanded, operator.getitem):
        return None
    d, ix = expanded.args
    if not (type(ix) is tuple and len(ix) == 2 and type(ix[0]) is slice
            and ix[0] == slice(None) and ix[1] is None):
        return None

    def grouped(node):
        return (_pending(node, operator.matmul) and isinstance(node.args[0], RemoteGroupsT)
                and node.args[0].groups is g)

    if not grouped(d) or d.args[1] is not w:
        return None
    gram = numerator is left
    if not gram:
        if not grouped(numerator) or not _pending(numerator.args[1], operator.mul):
            return None
        a, b = numerator.args[1].args
        if not ((a is w and unwrap(b) is g.design) or (b is w and unwrap(a) is g.design)):
            return None
    return graph.add("sparse_product", _single, (g, h, w, gram), {}, scan=True)


def _single(g, h, w, gram):
    return _products(g, h, w, gram, not gram)[0 if gram else 1]


def paired_products(nodes):
    """Share the weighted cells only for siblings using the same three objects."""
    batches = {}
    for node in nodes:
        if node.fun is _single:
            key = tuple(map(id, node.args[:3]))
            batches.setdefault(key, []).append(node)
    for batch in batches.values():
        if len(batch) < 2:
            continue
        kinds = {node.args[3] for node in batch}
        s, b = _products(*batch[0].args[:3], True in kinds, False in kinds)
        for node in batch:
            node.value = (s if node.args[3] else b).copy()


def _products(g, h, w, gram, rhs):
    """Return only occupied upper-triangle pairs and/or one RHS per h."""
    from scipy.sparse import csc_matrix
    from ._remote_columns import design_columns, _render_nodes
    from ._remote_groups import _metadata_from_rows

    d = g.design
    k, _ = g._sql_key()
    l, conv = h._sql_key()
    if conv is not None:
        l = _core.sql_text("fn", "text", [l])
    src = d._source
    cols = []
    if rhs:
        x = design_columns(d)
        cols = x._sql
        src = _render_nodes(src, x._nodes)
    ig, ih = (_core.sql_text("fn", "key", key) for key in (k, l))
    fields = [f"{ig} AS ig", f"{ih} AS ih", f"{w._sql[0]} AS wt"]
    fields.extend(f"CAST(({e}) AS DOUBLE) AS x{i}" for i, e in enumerate(cols))
    rows = f"SELECT {', '.join(fields)} FROM ({src}) AS s WHERE {d._filter}"
    # Compute d and b directly from observations, not sums of rounded cell totals.
    indices = range(len(cols))
    sums = ["CASE WHEN COUNT(wt) = COUNT(*) THEN SUM(wt) END AS n", "COUNT(*) AS nr"]
    sums.extend(f"CASE WHEN COUNT(x{i}) = COUNT(*) THEN SUM(wt * x{i}) END AS b{i}" for i in indices)
    cells = (f"SELECT ig, ih, GROUPING(ih) AS total, {', '.join(sums)} FROM ({rows}) AS r "
             "GROUP BY GROUPING SETS ((ig, ih), (ig))")
    totals = ("SELECT *, COUNT(*) OVER () AS ng, CASE WHEN isfinite(n) AND n <> 0 THEN n "
              "ELSE error('Group weight totals must be finite and nonzero') END AS denom "
              "FROM cells WHERE total = 1")
    queries = []
    if gram:
        # When both products run, count rows on the smaller RHS branch.
        counts = "NULL AS nr, NULL AS ng" if rhs else "SUM(a.nr) AS nr, MAX(t.ng) AS ng"
        nulls = "".join(f", NULL AS y{i}" for i in indices)
        # Divide the right operand first in both orientations. Reflection
        # alone can be wrong for extremely small or large weights.
        queries.append(f"SELECT a.ih AS i, c.ih AS j, FALSE AS rhs, {counts}, "
                       f"SUM(a.n * (c.n / t.denom)) AS v, SUM(c.n * (a.n / t.denom)) AS vt{nulls} "
                       "FROM cells a JOIN totals t ON a.ig = t.ig JOIN cells c ON a.ig = c.ig "
                       "WHERE a.total = 0 AND c.total = 0 AND a.ih <= c.ih GROUP BY a.ih, c.ih")
    if rhs:
        ys = "".join(f", CASE WHEN COUNT(t.b{i}) = COUNT(*) THEN SUM(a.n * (t.b{i} / t.denom)) END AS y{i}"
                     for i in indices)
        queries.append("SELECT a.ih AS i, a.ih AS j, TRUE AS rhs, SUM(a.nr) AS nr, MAX(t.ng) AS ng, "
                       f"NULL AS v, NULL AS vt{ys} FROM cells a JOIN totals t ON a.ig = t.ig "
                       "WHERE a.total = 0 GROUP BY a.ih")
    df = d._query(f"WITH cells AS ({cells}), totals AS ({totals}) " + " UNION ALL ".join(queries))
    # Every occupied h has a diagonal entry, even when its weights sum to zero.
    levels = df[df["rhs"]] if rhs else df[df["i"] == df["j"]]
    if "_metadata" not in vars(h):
        keys = levels[["i", "nr"]].rename(columns={"i": "k1", "nr": "n"})
        h._metadata = _metadata_from_rows(keys, h.key, conv)
    g._size = int(levels["ng"].iloc[0]) if len(levels) else 0
    d._remember_n(levels["nr"].sum())
    s = b = None
    if gram:
        pairs = df[~df["rhs"]]
        i = h._positions(pairs["i"].to_numpy(), conv)
        j = h._positions(pairs["j"].to_numpy(), conv)
        v = pairs["v"].to_numpy(dtype=float)
        off = i != j
        vt = pairs["vt"].to_numpy(dtype=float)
        s = csc_matrix((np.r_[v, vt[off]], (np.r_[i, j[off]], np.r_[j, i[off]])), shape=(h.G, h.G))
    if rhs:
        pos = h._positions(levels["i"].to_numpy(), conv)
        b = np.zeros((h.G, len(cols)))
        b[pos] = levels[[f"y{i}" for i in indices]].to_numpy(dtype=float, na_value=np.nan)
    return s, b
