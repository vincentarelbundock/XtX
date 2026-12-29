"""Recognize grouped scaling and standardization inside a fusion scope."""

from inspect import signature

import numpy as np

from ._design import Design, design_statistic
from ._graph import _Node, _missing
from ._numpy import unwrap
from ._remote import RemoteDesign
from ._remote_columns import design_columns
from ._remote_dialects import DialectConnection
from ._remote_groups import RemoteGroups, _Grouped


def _lookup(lookup, group, stat):
    """Match g @ design_statistic(X, stat, by=g), including .values."""
    if not isinstance(lookup, _Node) or lookup.name != "lookup" or lookup.args[0] is not group:
        return None
    node = lookup.args[1]
    if isinstance(node, _Node) and node.name == "values":
        node = node.args[0]
    if not isinstance(node, _Node) or node.fun is not design_statistic.__wrapped__:
        return None
    try:
        args = signature(node.fun).bind(*node.args, **node.kw).arguments
    except TypeError:
        return None  # Ordinary execution reports argument errors for live nodes.
    if (args.get("by") is group and type(args.get("stat")) is str and args["stat"] == stat
            and args.get("weights") is None):
        return unwrap(args["x"]), node


def transform(graph, x, scale):
    group = scale.args[0]
    sd = _lookup(scale, group, "sd")
    if sd is None:
        return None
    design, deviations = sd
    if unwrap(x) is design and isinstance(design, (Design, RemoteDesign)):
        return graph.add("grouped_scale", _scale, (design, scale), {})
    if (not isinstance(group, RemoteGroups) or not isinstance(design, RemoteDesign)
            or not isinstance(x, _Node) or x.name != "subtract" or x.value is not _missing
            or unwrap(x.args[0]) is not design or scale.value is not _missing):
        return None
    means = _lookup(x.args[1], group, "mean")
    if means is not None and means[0] is design and x.args[1].value is _missing:
        return graph.add("standardize", _standardize, (design, group, means[1], deviations), {})


def _scale(design, scales):
    # A matrix of group standard deviations divides element by element.
    # Ordinary design division is reserved for a single scale per row.
    x = design_columns(design) if isinstance(design, RemoteDesign) else np.asarray(design)
    return x / scales


def _standardize(design, group, means, deviations):
    from ._statistics import _query

    s = deviations.values
    if not isinstance(s, _Grouped) or not isinstance(means.values, _Grouped):
        return (design - group @ means) / (group @ deviations)
    key, exprs = s.inputs

    def query(source):
        return _query("mean_sd", exprs, key, None, source, design._filter,
                      not isinstance(design._con, DialectConnection))

    # Both halves reference one lookup node, so the renderer emits one
    # aggregate and one join even when downstream products reuse them.
    rows = _Grouped(group, query, 2 * s.k, False, "mean_sd", s.nodes, s.inputs).lookup()
    return (design - rows[:, :s.k]) / rows[:, s.k:]
