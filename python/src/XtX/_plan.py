"""The operations of a block as numbers, for the planner of the C core (xtx_plan() in core/plan.c), which decides what to
run, in what order and in which pass over the rows, and the steps that compute several operations at once."""
from __future__ import annotations

from inspect import signature
import operator
from typing import NamedTuple

import numpy as np

from . import _core
from ._design import Design, Transposed, _LocalMatrix, design_statistic, quadratic_diagonal
from ._diagonals import gram_diagonal
from ._graph import _mean, _missing, _Node, _same, _sum, _transpose, _values
from ._numpy import unwrap
from ._options import n_threads
from ._remote import RemoteDesign, RemoteTransposed
from ._remote_groups import RemoteGroups
from ._sweep import design_sweep

KIND, TYPE, STEP, _PACKETS = _core.plan_names()
STEP_NAMES = {v: k for k, v in STEP.items()}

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


_STATISTIC = signature(design_statistic.__wrapped__)


def statistic_arguments(fun, args, kw):
    """Inspect a statistic without calling it. Live nodes report invalid arguments at execution."""
    if fun is design_statistic.__wrapped__:
        try:
            return _STATISTIC.bind(*args, **kw).arguments
        except TypeError:
            pass
    return {}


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
        if type(a) in (Transposed, RemoteTransposed):
            return "cross", (a.design, b)
        return "product", args
    if n == 1 and (name == "crossprod" or fun is gram_diagonal.__wrapped__) and kw.keys() <= {"weights"}:
        w = kw.get("weights")
        kind = "gram" if name == "crossprod" else "gram_diagonal"
        return kind, args if w is None else (*args, w)
    if fun is quadratic_diagonal.__wrapped__ and n == 2 and not kw:
        return "quadratic", args
    if fun is design_sweep.__wrapped__:
        return "sweep", (*args, *kw.values()) if n else (kw["x"], *(v for k, v in kw.items() if k != "x"))
    if fun is design_statistic.__wrapped__:
        bound = statistic_arguments(fun, args, kw)
        stat, by = bound.get("stat"), bound.get("by")
        if type(stat) is str and stat == "varying" and isinstance(by, RemoteGroups) and bound.get("weights") is None:
            return "varying", (bound["x"], by)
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
        if not isinstance(x, _LocalMatrix):
            from ._row_sql import describe
            return describe(x)
        if not all(x.shape):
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

def _row_operand(x):
    if not isinstance(x, np.ndarray):
        return float(x)
    if np.ma.isMaskedArray(x):
        x = np.ma.asarray(x, dtype=np.float64).filled(np.nan)
    return np.ascontiguousarray(x, dtype=np.float64).reshape(-1)


def _borrow(designs, *, block=False):
    """Borrow local matrices for the duration of one call."""
    matrices = []
    for d in designs:
        if not isinstance(d, Design) or d._scale is not None or not d.n or not d.p:
            return None
        if d._dense is not None and d._dense.flags.f_contiguous:
            matrices.append(d._dense)
        elif d._dense is None and (not block or d.structured):
            matrices.append(d._core_design())
        else:
            return None
    return tuple(matrices)


def unpack(records, widths, levels, values):
    """Grouped buffers and SQL frames both store Fortran-flat results per row."""
    out = [] if levels is None else [levels]
    start = 0
    for i, (_, left, right, *_) in enumerate(records):
        p = widths[left] if left >= 0 else 1
        q = widths[right] if right >= 0 else 1
        stop = start + p * q
        x = values[:, start:stop] if isinstance(values, np.ndarray) else values[i]
        if left < 0:
            x = x[:, 0]
        elif right >= 0:
            x = x.reshape(len(x), q, p).swapaxes(1, 2)
        out.append(x[0] if levels is None else x)
        start = stop
    return tuple(out)


class RowProgram(NamedTuple):
    designs: tuple[int, ...]
    inputs: tuple[int, ...]
    results: np.ndarray
    ops: np.ndarray

    @property
    def outputs(self):
        return tuple(map(int, self.results[:, 0]))

    def products(self, selected):
        """Number just the grouped tables used by the selected outer products."""
        records = self.results[selected, :]
        tables = {}
        for pair in records[:, 1:3]:
            for side in (0, 1):
                source = self.designs[pair[side]]
                pair[side] = tables.setdefault(source, len(tables))
        return list(tables), self._replace(designs=tuple(tables), results=records)

    def execute(self, matrices, get, threads, selected=None, groups=(), finish=None, *, block=False):
        """Select reductions once for both backends, including grouped products."""
        if finish is not None:
            selected, finish = finish.products(selected)
        records = self.results if selected is None else self.results[selected, :]
        if matrices and isinstance(matrices[0], RemoteDesign):
            from ._row_sql import execute

            return execute(self.ops, matrices, tuple(get(i) for i in self.inputs), records, groups, finish, block)
        if block:
            matrices = _borrow(matrices, block=True)
            if not matrices:
                return None
        inputs = tuple(_row_operand(get(i)) for i in self.inputs)
        values = _core.tile_expr(matrices, inputs, self.ops, records, threads, *groups[:2])
        if values is None or not groups:
            return values
        if finish is not None:
            return finish.execute(values, None, threads)
        _, _, levels, widths = groups
        return unpack(records, widths, levels.copy(), values)


def primitive_matrices(matrices, op, value, threads):
    """A single instruction on already bound matrices."""
    if op == "quadratic":
        value = value.ravel(order="F")
    ans = _PRIMITIVES[op].execute(matrices, lambda _: value, threads)
    return None if ans is None else ans[0]


def primitive(X, op, value, Y=None):
    matrices = _borrow((X,) if Y is None else (X, Y))
    return None if matrices is None else primitive_matrices(matrices, op, value, n_threads())


def decode_rows(ids):
    """Design and input references, one record per reduction, then row instructions."""
    nd, nc, nr, *rest = ids
    end = nd + nc
    records = np.asarray(rest[end:], dtype=np.intc)
    return RowProgram(tuple(rest[:nd]), tuple(rest[nd:end]), records[:6 * nr].reshape(nr, 6),
                      records[6 * nr:].reshape(-1, 3))


_PRIMITIVES = {name: decode_rows(packet) for name, packet in _PACKETS.items()}


def rows(program, get):
    """Run all row reductions in a block and restore NumPy ranks and scalar types."""
    from ._explain import tiled as note

    # Finite underflow in the compiled program cannot signal NumPy warnings.
    if np.geterr()["under"] != "ignore":
        return None
    designs = tuple(unwrap(get(ref)) for ref in program.designs)
    ans = program.execute(designs, get, n_threads(), block=True)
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
