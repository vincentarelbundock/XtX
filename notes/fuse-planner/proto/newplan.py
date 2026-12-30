"""PROTOTYPE: the tile plans of a block from the shared C planner, in place of XtX._tile_plan.fuse_tiles()."""
import operator

import numpy as np

import _xtxplan
from XtX import _tile_plan, _tiled
from XtX._design import Design, Transposed
from XtX._graph import _Node, _missing
from XtX._numpy import unwrap

HOST, SAME, PRODUCT, CROSS, GRAM, SUM = 0, 32, 33, 34, 35, 36
OTHER, DESIGN, DOUBLE, INTEGER, LOGICAL = range(5)
_TYPES = {"f": DOUBLE, "i": INTEGER, "u": INTEGER, "b": LOGICAL}


def kind(node):
    """The kind of an operation and its inputs, or HOST."""
    fun, args = node.fun, node.args
    if node.kw:
        if node.name == "crossprod" and len(args) == 1 and node.kw.keys() == {"weights"} and type(unwrap(args[0])) is Design:
            return GRAM, (args[0], node.kw["weights"])
        return HOST, ()
    if node.name == "input":
        return SAME, args
    if fun is operator.matmul:
        a, b = args
        return (CROSS, (a.design, b)) if type(a) is Transposed else (PRODUCT, args)
    if node.name == "sum" and len(args) == 1:
        return SUM, args
    op = _tile_plan._OPERATORS.get(fun)
    if op is None and getattr(fun, "__name__", None) == "__call__":
        ufunc = getattr(fun, "__self__", None)
        op = _tile_plan._UFUNCS.get(ufunc)
        if node.name == "expit" and type(ufunc).__name__ == "ufunc" and type(ufunc).__module__ == "numpy":
            op = 15
    return (op, args) if op else (HOST, ())


def describe(x):
    if type(x) is np.ndarray and x.ndim <= 2 and x.dtype.kind in "fiub" and x.dtype.itemsize <= 8:
        kind = _TYPES[x.dtype.kind] if x.dtype.kind != "f" or x.dtype == np.float64 else OTHER
        return kind, x.ndim, x.shape[0] if x.ndim else 1, x.shape[1] if x.ndim == 2 else 1
    if type(x) in (float, np.float64):
        return DOUBLE, 0, 1, 1
    if type(x) is int and abs(x) <= 2**53:
        return INTEGER, 0, 1, 1
    if type(x) is Design and x._scale is None:
        return DESIGN, 2, x.n, x.p
    return None


def lower(nodes, roots):
    graph, outside, numbers = [], [], {}
    for node in nodes:
        done = node.value is not _missing
        what, args = (HOST, ()) if done else kind(node)
        inputs = []
        for x in args:
            if isinstance(x, _Node):
                inputs.append(x.number)
                continue
            x = unwrap(x)
            i = numbers.get(id(x))
            if i is None:
                outside.append(x)
                i = numbers[id(x)] = -len(outside)
            inputs.append(i)
        if what == HOST:
            inputs = node.deps
        graph += (what, node.scan | 2 * (node.number in roots) | 4 * done, len(inputs), *inputs)
    return graph, outside, [describe(n.value) if n.value is not _missing else None for n in nodes]


def fuse_tiles(nodes, stages, roots, *, preview=False):
    if np.geterr()["under"] != "ignore":
        return False
    graph, outside, done = lower(nodes, roots)
    _, _, plans = _xtxplan.plan(graph, [describe(x) for x in outside], done)
    if preview:
        return bool(plans)

    def value(i):
        return outside[-1 - i] if i < 0 else nodes[i].value

    def vector(x):
        return np.ascontiguousarray(x, dtype=float).reshape(-1) if type(x) is np.ndarray else float(x)

    fused = False
    for gram, cross, total, design, coef, column, g, h, s, program, inputs in plans:
        beta = None if coef == len(nodes) else vector(value(coef))
        result = _tiled.tiled(value(design), beta, np.reshape(program, (-1, 3)), [vector(value(i)) for i in inputs], g=g, h=h, total=s)
        if result is None:
            continue
        a, b, scalar = result
        if gram >= 0:
            nodes[gram].value = a
        nodes[cross].value = b[:, None] if column else b
        if total >= 0:
            nodes[total].value = np.float64(scalar)
        fused = True
    return fused


old = _tile_plan.fuse_tiles


def install():
    _tile_plan.fuse_tiles = fuse_tiles
