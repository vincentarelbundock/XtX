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
    x = w * design_columns(d) if rhs else None
    cols = x._sql if rhs else []
    df = d._query(_core.sql_text("sparse", f"({_render_nodes(d._source, x._nodes) if rhs else d._source})", d._filter,
                                 k, l, w._sql[0], cols, gram))
    # Every occupied h has a diagonal entry, even when its weights sum to zero.
    levels = df[df["rhs"] == 1] if rhs else df[df["i"] == df["j"]]
    if "_metadata" not in vars(h):
        keys = levels[["i", "nr"]].rename(columns={"i": "k1", "nr": "n"})
        h._metadata = _metadata_from_rows(keys, h.key, conv)
    g._size = int(levels["ng"].iloc[0]) if len(levels) else 0
    d._remember_n(levels["nr"].sum())
    s = b = None
    if gram:
        pairs = df[df["rhs"] == 0]
        i = h._positions(pairs["i"].to_numpy(), conv)
        j = h._positions(pairs["j"].to_numpy(), conv)
        z = pairs["z"].to_numpy(dtype=float)
        off = i != j
        zt = pairs["zt"].to_numpy(dtype=float)
        s = csc_matrix((np.r_[z, zt[off]], (np.r_[i, j[off]], np.r_[j, i[off]])), shape=(h.G, h.G))
    if rhs:
        pos = h._positions(levels["i"].to_numpy(), conv)
        b = np.zeros((h.G, len(cols)))
        b[pos] = levels[[f"v{i + 1}" for i in range(len(cols))]].to_numpy(dtype=float, na_value=np.nan)
    return s, b
