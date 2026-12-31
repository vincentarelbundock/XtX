"""The operations of a block as numbers, for the planner of the C core (xtx_plan() in core/plan.c), which decides what to
run, in what order and in which pass over the rows, and the steps that compute several operations at once."""
from __future__ import annotations

import operator
from typing import Any, NamedTuple

import numpy as np

from . import _core, _ops
from ._algebra import DesignColumns, DesignCombination, TransposedAlgebra, _bounded, _jspec
from ._design import Design, Transposed, _is_symmetric, design_statistic, quadratic_diagonal
from ._diagonals import gram_diagonal
from ._graph import _mean, _missing, _Node, _same, _sum, _transpose, _values
from ._numpy import unwrap
from ._options import n_threads
from ._remote_groups import RemoteGroups
from ._sweep import design_sweep

KIND, TYPE, STEP = _core.plan_names()
STEP_NAMES = {v: k for k, v in STEP.items()}
NONE = _core.PLAN_NONE

# The function of an operation, never an unrelated one with the same name or a reduction method.
_KINDS = {
    f: KIND[name] for name, *funs in (
        ("add", operator.add, np.add.__call__), ("subtract", operator.sub, np.subtract.__call__),
        ("multiply", operator.mul, np.multiply.__call__), ("divide", operator.truediv, np.divide.__call__),
        ("power", operator.pow, np.power.__call__), ("negative", operator.neg, np.negative.__call__),
        ("absolute", operator.abs, np.absolute.__call__), ("exp", np.exp.__call__), ("log", np.log.__call__),
        ("log1p", np.log1p.__call__), ("expm1", np.expm1.__call__), ("sqrt", np.sqrt.__call__),
        ("sign", np.sign.__call__), ("less", np.less.__call__), ("same", _same, _values),
        ("transpose", _transpose, np.transpose),
        ("sum", _sum, np.sum), ("mean", _mean, np.mean), ("inverse", np.linalg.inv)) for f in funs}
_NUMBERS = (TYPE["double"], TYPE["integer"])


def _constant_varying(x, stat, by=None, *, weights=None):
    from ._statistics import statistic

    return statistic(unwrap(x), stat, by, weights, constant=True)


def _lower(name, fun, args, kw):
    """The kind of an operation and the operands that decide its plan, or None for one that only Python knows."""
    n = len(args)
    if fun is operator.matmul:
        a, b = args
        if name == "lookup":
            return "lookup", args
        if type(a) in (Transposed, TransposedAlgebra):
            return "cross", (a.design, b)
        return "product", args
    if name == "crossprod" and n == 1 and kw.keys() <= {"weights"}:
        w = kw.get("weights")
        return "gram", args if w is None else (*args, w)
    if fun is gram_diagonal.__wrapped__ and n == 1:
        w = kw.get("weights")
        return "gram_diagonal", args if w is None else (*args, w)
    if fun is quadratic_diagonal.__wrapped__ and n == 2 and not kw:
        return "quadratic", args
    if fun is design_sweep.__wrapped__:
        return "sweep", (*args, *kw.values()) if n else (kw["x"], *(v for k, v in kw.items() if k != "x"))
    if fun is design_statistic.__wrapped__:
        x, stat, by = (*args, *(kw.get(k) for k in ("x", "stat", "by")[n:]))
        if type(stat) is str and stat == "varying" and isinstance(by, RemoteGroups) and kw.get("weights") is None:
            return "varying", (x, by)
        return None
    if name in ("group_count", "row_count"):
        return name, ()
    if fun is operator.getitem:
        key = args[1]  # (w[:, None])
        column = type(key) is tuple and len(key) == 2 and type(key[0]) is slice and key[0] == slice(None) and key[1] is None
        return ("column", args[:1]) if column else None
    if name == "expit" and n == 1 and not kw:
        from scipy.special import expit

        return (name, args) if fun == expit.__call__ else None
    return None


class GraphBuilder:
    """External operands count down from -1. Operations count up from zero."""

    def __init__(self):
        self.values, self.about, self._numbers = [], [], {}
        self.records, self.shared = [], {}

    def external(self, value, description):
        self.values.append(value)
        self.about.append(description)
        return -len(self.values)

    def placeholder(self, *, design=False):
        description = (TYPE["design"], 2, 0, 0, 0, 0) if design else (TYPE["double"], 1, 0, 1, 0, 0)
        return self.external(_missing, description)

    def literals(self):
        return tuple(x for x in self.values if x is not _missing)

    def number(self, x):
        if isinstance(x, _Node):
            return x.number
        x = unwrap(x)
        if type(x) in (float, int):
            key = type(x), repr(x)
        elif isinstance(x, Design):  # (one design, whatever its row scale is, has one description and one cache)
            key = id(x._structure), id(x._dense), id(x._cache), id(x._scale)
        else:
            key = id(x)
        found = self._numbers.get(key)
        if found is None:
            found = self._numbers[key] = self.external(x, self.describe(x))
        return found

    def describe(self, x, outside=True):
        """Type, number of dimensions, rows, columns, and the numbers of the design and of the weights of a scaled
        design, or None for a value that the planner cannot use."""
        if type(x) is np.ndarray:
            if x.ndim > 2:
                return None
            k = x.dtype.kind
            t = "double" if x.dtype == np.float64 else "integer" if k in "iu" else "logical" if k == "b" else "other"
            shape = (*x.shape, 1, 1)
            return TYPE[t], x.ndim, shape[0], shape[1], 0, 0
        if type(x) in (float, np.float64):
            return TYPE["double"], 0, 1, 1, 0, 0
        if type(x) is int:
            return (TYPE["integer"], 0, 1, 1, 0, 0) if abs(x) <= 2**53 else None
        if isinstance(x, np.integer):
            return TYPE["integer"], 0, 1, 1, 0, 0
        if not isinstance(x, (Design, DesignCombination, DesignColumns)) or not all(x.shape):
            return None
        if type(x) is Design and x._scale is None:
            return TYPE["dense" if x._structure is None else "design"], 2, *x.shape, 0, 0
        if type(x) is Design and outside:
            return TYPE["scaled"], 2, *x.shape, self.number(x._unscaled()), self.number(x._scale)
        return TYPE["combined"], 2, *x.shape, 0, 0


    def emit(self, op, *inputs, scan=False, share=True):
        kind = KIND[op] if isinstance(op, str) else op
        row = (kind, int(scan), len(inputs), *inputs)
        number = len(self.records)
        if share is not None:
            number = self.shared.setdefault((share, *row), number)
        if number == len(self.records):
            self.records.append(row)
        return number

    def record(self, name, fun, args, kw, scan, refs):
        """Lower a live operation. External arrays can change, so only share
        calls on results and scalars, or a lookup of a result by group."""
        kind = _KINDS.get(fun)
        if kind is not None and not kw and len(args) == (2 if kind <= KIND["power"] or kind == KIND["less"] else 1):
            operands = args
        else:
            found = _lower(name, fun, args, kw)
            if found is None:
                return self.emit("host", *refs, scan=scan, share=None)
            kind, operands = KIND[found[0]], found[1]
        inputs = [self.number(x) for x in operands]
        inputs += [i for i in refs if i not in inputs]
        outside = [self.about[-1 - i] for i in inputs if i < 0]
        share = len(outside) < len(inputs) and (kind == KIND["lookup"] or
                                               all(v and v[0] in _NUMBERS and not v[1] for v in outside))
        # Different Python functions can lower to the same operation.
        return self.emit(kind, *inputs, scan=scan, share=fun if share else None)

    def plan(self, state=None, nodes=()):
        values = [None if n.value is _missing else self.describe(n.value, outside=False) for n in nodes]
        graph = [i for row in self.records for i in row]
        stages, steps = _core.plan(graph, state, self.about, values)
        return stages, [(STEP_NAMES[k], decode_rows(ids) if k == STEP["rows"] else ids) for k, *ids in steps]


# ---- The steps that compute several operations. None when a kernel refuses the data. ----

def _vector(x):
    """A vector or a single column of numbers, as contiguous doubles."""
    return np.ascontiguousarray(x, dtype=np.float64).reshape(-1)


def _row_operand(x):
    if not isinstance(x, np.ndarray):
        return float(x)
    if np.ma.isMaskedArray(x):
        x = np.ma.asarray(x, dtype=np.float64).filled(np.nan)
    return _vector(x)


class RowProgram(NamedTuple):
    designs: tuple[int, ...]
    inputs: tuple[int, ...]
    results: np.ndarray
    ops: np.ndarray

    @property
    def outputs(self):
        return tuple(map(int, self.results[:, 0]))

    def execute(self, matrices, get, threads, selected=None):
        inputs = tuple(_row_operand(get(i)) for i in self.inputs)
        results = self.results if selected is None else self.results[selected, :]
        return _core.tile_expr(matrices, inputs, self.ops, results, threads)


def decode_rows(ids):
    """Design and input references, one record per reduction, then row instructions."""
    nd, nc, nr, *rest = ids
    end = nd + nc
    records = np.asarray(rest[end:], dtype=np.intc)
    return RowProgram(tuple(rest[:nd]), tuple(rest[nd:end]), records[:6 * nr].reshape(nr, 6),
                      records[6 * nr:].reshape(-1, 3))


def rows(program, get):
    """Run all row reductions in a block and restore NumPy ranks and scalar types."""
    from ._explain import tiled as note

    # Finite underflow in the compiled program cannot signal NumPy warnings.
    if np.geterr()["under"] != "ignore":
        return None
    matrices = []
    for ref in program.designs:
        d = unwrap(get(ref))
        if not isinstance(d, Design) or d._scale is not None or not d.n or not d.p:
            return None
        if d._dense is not None and d._dense.flags.f_contiguous:
            matrices.append(d._dense)
        elif d.structured:
            matrices.append(d._core_design())
        else:
            return None
    ans = program.execute(tuple(matrices), get, n_threads())
    if ans is None:
        return None
    note()
    out = {}
    for (node, left, right, _, ndim, logical), value in zip(program.results, ans):
        if left < 0:
            value = np.int64(value) if logical else np.float64(value)
        elif right < 0 and ndim == 2:
            value = value[:, None]
        out[int(node)] = value
    return out


def _normal_equations(x: Design, Y: np.ndarray, w: np.ndarray | None, response_gram: bool):
    """Compute the response square only when requested."""
    return _ops.gram(x, w, Y, pair=not response_gram)


def gram(ids, get):
    """Share design moments for X'WX, X'WY and any requested Y'WY."""
    gram, x, w, *rest = ids
    d = get(x)
    w = None if w == NONE else _vector(get(w))
    if not _bounded(d) or not d.structured or (w is not None and not _core.safe_product(w)):
        return None
    parts = list(zip(rest[::3], rest[1::3], rest[2::3]))
    ys = {y: get(y) for _, y, _ in parts}
    at, start = {}, 0
    for y, v in ys.items():
        stop = start + (1 if v.ndim == 1 else v.shape[1])
        at[y] = start if v.ndim == 1 else slice(start, stop)
        start = stop
    if len(ys) == 1:
        Y = np.asfortranarray(next(iter(ys.values())), dtype=np.float64)
    else:
        Y = np.empty((d.n, start), dtype=np.float64, order="F")
        for y, v in ys.items():
            Y[:, at[y]] = v
    if not _core.safe_product(Y):
        return None
    own_gram = any(own for _, _, own in parts)
    result = _normal_equations(d, Y, w, own_gram)
    if result is None:
        return None
    if own_gram:
        p = d.p
        G = result[:p, :p].copy(order="F")
        rhs, square = result[:p, p:], result[p:, p:]
    else:
        G, rhs = result
    out = {gram: G}
    for i, y, own in parts:
        block = square[at[y], at[y]] if own else rhs[:, at[y]]
        # Release the augmented matrix and keep repeated results independent.
        if (own_gram or len(parts) > 1) and isinstance(block, np.ndarray):
            block = block.copy(order="F")
        out[i] = block
    return out


def _predict(x: Any, b: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """X b and diag(X V X'), which share the look-up of each row's terms."""
    if isinstance(x, Design):
        if x._scale is not None and x._can_fold_scale(V) and x._can_fold_scale(b):
            ans = _predict(x._unscaled(), b, V)
            return ans and (x._scale * ans[0], x._scale**2 * ans[1])
        if x._structure is None:
            dense = x._scale is None and x._dense.flags.f_contiguous
            return _core.dense_quad(x._dense, V, x._threads(), b) if dense else None
        if (x._scale is None and x.structured and _core.safe_product(V)
                and _core.safe_product(b) and not (_ops.quad_sparse_rows(x) and _is_symmetric(V))):
            ans = _core.contract_predict(x._core_design(), b, V, float(_ops.QUAD_CAP), n_threads())
            if ans is not None and _core.all_finite(ans[0]) and _core.all_finite(ans[1]):
                return ans
    outer = None
    if isinstance(x, DesignCombination) and x._outer is not None:
        if x._fold(V) and x._fold(b):
            outer = x._outer
        else:
            x = x._distributed()
    xb, q = _core.rows_predict(_jspec(x, None), b, V, n_threads())
    return (xb, q) if outer is None else (outer * xb, outer**2 * q)


def predict(ids, nodes):
    """X b and diag(X V X')."""
    fit, diagonal = ids

    def read(x):
        return unwrap(x.value if isinstance(x, _Node) else x)

    x, b = map(read, nodes[fit].args)
    V = read(nodes[diagonal].args[1])
    if type(x) not in (Design, DesignCombination) or not _bounded(x):
        return None
    for v, shapes in ((b, ((x.p,), (x.p, 1))), (V, ((x.p, x.p),))):
        if type(v) is not np.ndarray or v.shape not in shapes or v.dtype.kind not in "fiu":
            return None
    column = b.ndim == 2
    b, V = _vector(b), np.asarray(V, dtype=np.float64)
    if not _core.safe_product(b) or not _core.safe_product(V):
        return None
    ans = _predict(x, b, V)
    return ans and {fit: ans[0][:, None] if column else ans[0], diagonal: ans[1]}


def copy(ids, get, nodes):
    """The same Gram matrix as another operation, or its diagonal, in an array of its own."""
    i, source = ids
    G = get(source)
    if nodes[i].fun is gram_diagonal.__wrapped__:
        G = G.diagonal()
        if not np.isfinite(G).all():
            return None
    return {i: G.copy(order="K")}
