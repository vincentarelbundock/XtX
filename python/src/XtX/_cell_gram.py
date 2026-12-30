"""Reduce an explicitly normalized table of grouped sums inside SQL."""
from inspect import signature
import operator

import numpy as np

from . import _core
from ._graph import _Node, _missing


def _pending(node, name):
    return isinstance(node, _Node) and node.name == name and node.value is _missing


def _sums(node):
    """Only g.T @ X and design_statistic(X, 'sum', by=g).values give a table."""
    from ._remote_groups import RemoteGroups, RemoteGroupsT
    from ._remote import RemoteDesign
    from ._remote_columns import RemoteColumn
    from ._numpy import unwrap
    from ._design import design_statistic

    if _pending(node, "matmul"):
        a, b = node.args
        if not isinstance(a, RemoteGroupsT):
            return False
        # In particular a sparse cross-tabulation has different indexing
        # and multiplication semantics. Only accept known matrix inputs.
        return (isinstance(unwrap(b), RemoteDesign) or _pending(b, "column_stack")
                or (isinstance(b, RemoteColumn) and not b._vec) or type(b) in (list, tuple))
    if _pending(node, "values"):
        s = node.args[0]
        if _pending(s, "design_statistic") and s.fun is design_statistic.__wrapped__:
            try:
                args = signature(s.fun).bind(*s.args, **s.kw).arguments
            except TypeError:
                return False
            stat = args.get("stat", "sum")
            return type(stat) is str and stat == "sum" and isinstance(args.get("by"), RemoteGroups)
    return False


def _selection(node):
    if _pending(node, "getitem"):
        src, key = node.args
        if type(key) is tuple and len(key) in (2, 3) and type(key[0]) is slice and key[0] == slice(None):
            return src, key[1:]
    return None, ()


def _integer(j):
    return type(j) is int or isinstance(j, np.integer)


def total(graph, node):
    src, key = _selection(node)
    if len(key) == 1 and _integer(key[0]) and _sums(src):
        return graph.add("cell_sum", _reduce, (src, key[0], None), {}, scan=True)


def gram(graph, ratio):
    """Recognize A.T @ A, A = S[:, cols] / sqrt(S[:, j:j+1]).

    The singleton column axis matters: dividing by a vector scales columns
    rather than rows when the table happens to be square.
    """
    if ratio.fun is not operator.truediv or ratio.value is not _missing:
        return None
    numerator, scale = ratio.args
    scale_src, key = _selection(scale)
    expanded = len(key) == 1 and key[0] is None
    if expanded:
        scale = scale_src
    if not _pending(scale, "sqrt") or scale.kw or len(scale.args) != 1:
        return None
    src, key = _selection(scale.args[0])
    if not expanded and len(key) == 1 and key[0] is None:
        src, key = _selection(src)
        expanded = True
    if not _sums(src):
        return None
    if len(key) == 2 and key[1] is None and not expanded:
        expanded = True
        key = key[:1]
    if len(key) != 1:
        return None
    j = key[0]
    if expanded:
        if not _integer(j):
            return None
    elif type(j) is slice and j.step is None and _integer(j.stop) and j.stop > 0 and (
            j.start is None or _integer(j.start)) and (j.start or 0) == j.stop - 1:
        j = j.stop - 1
    elif type(j) is list and len(j) == 1 and _integer(j[0]):
        j = j[0]
    else:
        return None
    cols = slice(None)
    if numerator is not src:
        left, pick = _selection(numerator)
        if left is not src or len(pick) != 1:
            return None
        cols = pick[0]
        if not (type(cols) is slice or (type(cols) is list and all(map(_integer, cols))) or
                (type(cols) is np.ndarray and cols.ndim == 1 and cols.dtype.kind in "iu")):
            return None
    return graph.add("cell_gram", _reduce, (src, j, cols), {}, scan=True)


def _reduce(table, j, cols):
    from ._remote_groups import _Grouped, _row_gram

    def ordinary():
        a = np.asarray(table)
        if cols is None:
            return a[:, j].sum()
        z = a[:, cols] / np.sqrt(a[:, j, None])
        return z.T @ z

    if not isinstance(table, _Grouped) or table.vec or table.stat != "sum":
        return ordinary()
    d = table.g.design
    index = np.arange(1, table.k + 1)
    selected = None if cols is None else index[cols]
    # Identical sources allow sibling reductions to share the same query.
    row = d._query(_core.sql_text("gram", table.sql, selected, index[j]))
    one = row.iloc[0]
    table.g._size = int(one["n"])
    d._remember_n(int(one["nr"]))
    if cols is None:
        return np.float64(one["total"] if one["present"] == one["n"] else np.nan)
    if one["valid"] != one["n"]:
        return ordinary()
    return _row_gram(row, len(selected))
