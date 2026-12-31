"""Scoped algebra. The host records and runs the operations, the shared core plans them (_plan.py)."""

from __future__ import annotations

import inspect
import operator
import threading
from contextlib import suppress
from contextvars import ContextVar
from copy import copy, deepcopy
from functools import cache, wraps
from typing import Any, Callable, TypeVar

import numpy as np

from . import _core

_active = ContextVar("xtx_graph", default=None)
requested_counts = ContextVar("xtx_requested_counts", default=())
executing = ContextVar("xtx_executing", default=None)
_missing = object()
_F = TypeVar("_F", bound=Callable[..., Any])  # (a type checker sees the function that is decorated)


def active():
    """The open block that records the operations of this thread, or None. A task or a thread that started inside a
    block has a copy of its context, and a generator can leave a block open there: neither belongs to the block."""
    graph = _active.get()
    return graph if graph is not None and not graph.closed and graph.thread == threading.get_ident() else None


def record(fun: _F) -> _F:
    """Entry points on ordinary XtX objects. Outside a block dispatch as usual."""
    @wraps(fun)
    def call(*args, **kw):
        graph = active()
        if graph is None:
            return fun(*args, **kw)
        name = fun.__name__
        if name == "__matmul__":
            return graph.product(*args)
        if name == "__sub__":
            return graph.add("subtract", operator.sub, args, kw)
        if name == "__mul__":
            return graph.add("multiply", operator.mul, args, kw)
        if (name == "__truediv__" and len(args) == 2 and not kw
                and isinstance(args[1], _Node) and args[1].name == "lookup"):
            return graph.divide(*args)
        return graph.add(name, fun, args, kw, scan=name in
                         ("crossprod", "design_statistic", "gram_diagonal", "mean", "sum", "min", "max"))
    return call


def eager(fun: _F) -> _F:
    """An operation that a block computes at once: its own steps are not recorded."""
    @wraps(fun)
    def call(*args, **kw):
        graph = _active.get()
        if graph is None:
            return fun(*args, **kw)
        args, kw = graph.compute((args, kw))
        token = _active.set(None)
        try:
            return fun(*args, **kw)
        finally:
            _active.reset(token)
    return call


def _map(x, visit):
    if isinstance(x, _Node):
        return visit(x)
    if type(x) in (tuple, list):
        return type(x)(_map(y, visit) for y in x)
    if type(x) is dict:
        return {k: _map(v, visit) for k, v in x.items()}
    return x


def _references(x, graph, refs):
    """Report no nodes (0), direct references (1) or references inside a list or dict (2)."""
    if isinstance(x, _Node):
        if x.graph is not graph:
            raise ValueError("An operand belongs to another design_fuse() scope.")
        refs.add(x.number)
        return 1
    if type(x) in (tuple, list, dict):
        found = 0
        for value in x.values() if type(x) is dict else x:
            kind = _references(value, graph, refs)
            if kind > found:
                found = kind
        return 2 if found and type(x) is not tuple else found
    return 0


def collect(value, read=lambda node: node.value):
    """`value` with the results of its nodes, each in an array of its own. A block computes a repeated expression once,
    and a transpose is a view of its operand: without a copy, a change of one result would change the other."""
    owners = set()

    def visit(node):
        x = read(node)
        if type(x) is np.ndarray:
            owner = id(x if x.base is None else x.base)
            if owner in owners:
                result = x.copy(order="K")
                if not x.flags.writeable:
                    result.flags.writeable = False
                return result
            owners.add(owner)
        return x

    return _map(value, visit)


def _result(x, scores):
    if type(x) is np.ndarray:
        return x
    from ._groups import GroupStatistics
    from ._remote_groups import _Grouped, _Counts

    if isinstance(x, _Grouped):
        if scores.get(id(x)) is None:
            scores[id(x)] = np.asarray(x)
        return scores[id(x)]
    if isinstance(x, _Counts):
        return np.asarray(x)
    if isinstance(x, GroupStatistics) and isinstance(x.values, _Grouped):
        return GroupStatistics(_result(x.values, scores), x.columns, x.levels)
    return x


def _within(x, g, means):
    """Consume only a block of centered rows at a time. No cancellation-prone
    subtraction of two Gram matrices, even with a large common offset."""
    from ._design import Design

    m = np.asfortranarray(means, dtype=float)
    if m.shape != (g.G, x.shape[1]) or x.shape[0] != g.n:
        z = np.asarray(x) - g @ m
        return z.T @ z
    width = x.shape[1]
    out = np.zeros((width, width))
    step = _core.block_rows(width, True)
    for start in range(0, g.n, step):
        stop = min(start + step, g.n)
        block = x._fill_rows(start, stop) if isinstance(x, Design) else x[start:stop]
        z = block - _core.group_lookup(m, g.codes[start:stop])
        out += z.T @ z
    return out


def _divide_entries(x, s):
    """D / (g @ design_statistic(D, stat, by=g)): each entry by the statistic of its column in the group of its row.
    One statistic for each row scales the rows of the design, as it does outside of a block."""
    from ._design import Design
    from ._numpy import unwrap
    from ._remote import RemoteDesign
    from ._remote_columns import design_columns

    x = unwrap(x)
    if isinstance(x, RemoteDesign) and 1 < x.p == getattr(s, "k", 1):
        x = design_columns(x)
    elif isinstance(x, Design) and x.p > 1 and np.shape(s) == x.shape:
        x = np.asarray(x)
    return x / s


# One function for each operation: _plan.py knows an operation by its function.
_transpose = operator.attrgetter("T")
_values = operator.attrgetter("values")


def _same(x):
    return x


def _row_view(shape):
    """A vector or column view whose length will be checked by the row compiler."""
    if type(shape) is int:
        shape = (shape,)
    if type(shape) is tuple and all(type(i) is int for i in shape):
        if shape == (-1, 1):
            return "column"
        if shape == (-1,):
            return "vector"


def _sum(x, *args, **kw):
    return x.sum(*args, **kw)


def _mean(x, *args, **kw):
    return x.mean(*args, **kw)


def _crossprod(x, *args, **kw):
    return x.crossprod(*args, **kw)


# Methods that change an array in place. Operations recorded before the call would read the changed value.
_MUTATORS = frozenset(("fill", "partition", "put", "resize", "setfield", "setflags", "sort"))
_WRITES = frozenset((np.copyto, np.fill_diagonal, np.place, np.put, np.put_along_axis, np.putmask))


@cache
def _write_args(func):
    """NumPy dispatch leaves positional destinations in args, unlike a ufunc."""
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        # Older NumPy versions do not expose signatures for these builtins.
        return ((2, "out"),) if func in (np.dot, np.concatenate) else ()
    return tuple((i, p.name) for i, p in enumerate(parameters)
                 if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                 and (p.name in ("out", "overwrite_input") or func is np.nan_to_num and p.name == "copy"))


def _matrix_operand(value):
    """Prove two-dimensionality without asking a deferred value for its shape."""
    while isinstance(value, _Node):
        if value.value is not _missing:
            value = value.value
            break
        if not value.kw and value.fun is np.linalg.inv and len(value.args) == 1:
            value = value.args[0]
        elif (not value.kw and value.fun is np.linalg.solve and len(value.args) == 2
              and type(value.args[1]) is np.ndarray and value.args[1].ndim == 2):
            value = value.args[0]
        else:
            return _matrix_product(value)
    return type(value) is np.ndarray and value.ndim == 2


def _matrix_product(node):
    """Products known to produce an ordinary two-dimensional ndarray."""
    while (node.fun is _transpose or node.fun is np.transpose) and len(node.args) == 1 and not node.kw:
        if node.value is not _missing or not isinstance(node.args[0], _Node):
            return False
        node = node.args[0]
    if node.graph.compress or node.graph.closed or node.value is not _missing:
        return False
    from ._design import Design, Transposed
    from ._algebra import DesignColumns, DesignCombination, TransposedAlgebra

    if node.fun is Design.crossprod.__wrapped__:
        return len(node.args) == 1 and type(node.args[0]) is Design and node.kw.keys() <= {"weights"}
    if node.fun is operator.matmul:
        if node.graph.outside.plain:
            kinds = node.graph.planner.KIND
            kind = node.graph.records[node.offset]
            if kind == kinds["gram"]:
                return True
            if kind == kinds["right_transpose"]:
                if not isinstance(node.args[1], _Node):
                    return True
                v = node.args[0].args[1]
                return _matrix_operand(v.args[0] if isinstance(v, _Node) and v.fun is _same else v)
        a, b = node.args
        local = (Design, DesignColumns, DesignCombination)
        if (type(b) in (Transposed, TransposedAlgebra) and type(b.design) in local and isinstance(a, _Node)
                and a.fun is operator.matmul and type(a.args[0]) in local):
            return _matrix_operand(a.args[1])
        # Transposed.__matmul__ unwraps Formulaic's model matrix proxy.
        # Use the same identity test before lowering its default trace.
        from ._numpy import unwrap

        return type(a) is Transposed and type(a.design) is Design and a.design is unwrap(b)
    return False


def _main_diagonal(func, args, kw):
    """Recognize exact default options without coercing arrays or accepting duplicate arguments."""
    defaults = (("k", 0),) if func is np.diag else (("offset", 0), ("axis1", 0), ("axis2", 1))
    if func is np.trace:
        defaults += (("dtype", None), ("out", None))
    if len(args) > len(defaults) or not kw.keys() <= {name for name, _ in defaults[len(args):]}:
        return False
    for i, (name, default) in enumerate(defaults):
        v = args[i] if i < len(args) else kw.get(name, default)
        if type(v) is not type(default) or v != default:
            return False
    return True


@cache
def _operands():
    """The classes of the operands of a product. (An import in a function takes time at each call.)"""
    from ._design import Design
    from ._groups import Groups
    from ._numpy import TransposedMatrix
    from ._remote import RemoteTransposed
    from ._remote_columns import RemoteColumn, RemoteColumnT
    from ._remote_groups import RemoteGroups

    return Design, Groups, TransposedMatrix, RemoteTransposed, RemoteColumn, RemoteColumnT, RemoteGroups


class _Node(np.lib.mixins.NDArrayOperatorsMixin):
    __array_priority__ = 1000

    def __init__(self, graph, name, fun, args, kw):
        self.graph, self.number = graph, len(graph.nodes)
        self.offset = len(graph.records)
        self.name, self.fun, self.args, self.kw = name, fun, args, kw
        self.value = _missing

    @property
    def T(self):
        return self.graph.add("transpose", _transpose, (self,), {})

    @property
    def values(self):
        return self.graph.add("values", _values, (self,), {})

    @property
    def index(self):
        return self.graph.add("index", operator.attrgetter("index"), (self,), {})

    @property
    def levels(self):
        return self.graph.add("levels", operator.attrgetter("levels"), (self,), {})

    @property
    def columns(self):
        return self.graph.add("columns", operator.attrgetter("columns"), (self,), {})

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def shape(self):
        if type(self.value) is np.ndarray:
            return self.value.shape
        if self.name == "crossprod" and not self.kw and len(self.args) == 1:
            p = self.args[0].shape[1]
            return (p, p)
        if self.name == "design_sweep":
            x = self.args[0] if self.args else self.kw["x"]
            shape = getattr(x, "shape", None)
            return shape if shape is not None else np.shape(x)
        if self.name in ("input", "inv", "standardize"):
            return self.args[0].shape
        if self.name == "transpose":
            return self.args[0].shape[::-1]
        if self.name == "solve" and len(self.args) == 2:
            return self.args[1].shape
        if self.name in ("matmul", "lookup"):
            left, right = (getattr(x, "shape", ()) for x in self.args)
            if 1 <= len(left) <= 2 and 1 <= len(right) <= 2:
                return left[:-1] + right[1:]
        return np.shape(self.graph.compute(self))

    def __getitem__(self, key):
        return self.graph.add("getitem", operator.getitem, (self, key), {})

    def __matmul__(self, other):
        return self.graph.product(self, other)

    def __rmatmul__(self, other):
        return self.graph.product(other, self)

    def __truediv__(self, other):
        return self.graph.divide(self, other)

    def __mul__(self, other):
        return self.graph.add("multiply", operator.mul, (self, other), {})

    def __rmul__(self, other):
        return self.graph.add("multiply", operator.mul, (other, self), {})

    def __array__(self, dtype=None, copy=None):
        return np.array(self.graph.compute(self), dtype=dtype, copy=copy)

    def __iter__(self):
        return iter(self.graph.compute(self))

    def __len__(self):
        return len(self.graph.compute(self))

    def __float__(self):
        return float(self.graph.compute(self))

    def __int__(self):
        return int(self.graph.compute(self))

    def __round__(self, ndigits=None):
        return round(self.graph.compute(self), ndigits)

    def __repr__(self):
        if self.graph.closed:
            return "<finished design_fuse() operation>"
        return repr(self.graph.compute(self))

    def __str__(self):
        return repr(self) if self.graph.closed else str(self.graph.compute(self))

    def __format__(self, spec):
        return format(self.graph.compute(self), spec)

    def __copy__(self):
        return copy(self.graph.compute(self))

    def __deepcopy__(self, memo):
        return deepcopy(self.graph.compute(self), memo)

    def __getattr__(self, name):
        """Any other attribute or method is that of the value, computed now: x.std(), x.dtype, x.tolist()."""
        if name.startswith("_"):  # (what Python and NumPy look for to learn what an object can do)
            raise AttributeError(f"A design_fuse() operation has no attribute {name!r}.")
        if name in _MUTATORS:
            raise TypeError("Use compute() before mutating an array.")
        if name == "reshape" and self.graph.outside is not None and self.graph.outside.plain:
            def reshape(*args, **kw):
                shape = args[0] if len(args) == 1 and type(args[0]) is tuple else args
                if not kw and _row_view(shape):
                    return np.reshape(self, shape)
                return self.graph.compute(self).reshape(*args, **kw)
            return reshape
        if name in ("diagonal", "trace") and _matrix_product(self):
            def method(*args, **kw):
                func = np.trace if name == "trace" else np.diagonal
                if _main_diagonal(func, args, kw):
                    return func(self)
                return getattr(self.graph.compute(self), name)(*args, **kw)
            return method
        return getattr(self.graph.compute(self), name)

    def __bool__(self):
        return bool(self.graph.compute(self))

    def __array_function__(self, func, types, args, kwargs):
        if func in _WRITES or kwargs.get("out") is not None:
            raise TypeError("Use compute() before writing into an output array.")
        if len(args) > 1 or "overwrite_input" in kwargs or func is np.nan_to_num:
            for i, name in _write_args(func):
                if i >= len(args) and name not in kwargs:
                    continue
                v = args[i] if i < len(args) else kwargs[name]
                default = {"out": None, "overwrite_input": False, "copy": True}[name]
                if v is not default:
                    raise TypeError("Use compute() before mutating an array.")
        if func in (np.diag, np.diagonal, np.trace) and _matrix_product(self):
            key = "v" if func is np.diag else "a"
            if not args and kwargs.get(key) is self:
                args, kwargs = (self,), {k: v for k, v in kwargs.items() if k != key}
            if args and args[0] is self and _main_diagonal(func, args[1:], kwargs):
                # Plain inputs can change rank before execution. On fallback
                # retain np.diag's vector behavior and reduce only the last
                # (diagonal) axis for a higher-rank trace.
                if self.graph.outside.plain:
                    if func is np.diag:
                        return self.graph.add("diag", np.diag, (self,), {})
                    if func is np.trace:
                        return np.diagonal(self).sum(axis=-1)
                diagonal = self.graph.add("diagonal", np.diagonal, (self,), {})
                return diagonal.sum() if func is np.trace else diagonal
        name = "permute" if func is np.transpose and (kwargs or len(args) > 1) else func.__name__
        return self.graph.add(name, func, args, kwargs, scan=func in (np.sum, np.mean, np.dot))

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method == "at" or kwargs.get("out") is not None:
            raise TypeError("Use compute() before mutating an array.")
        if ufunc is np.matmul and method == "__call__" and not kwargs:
            return self.graph.product(*args)
        # The name says what a node computes: add.reduce, add.accumulate and multiply.outer are not add or multiply.
        name = ufunc.__name__ if method == "__call__" else f"{ufunc.__name__}.{method}"
        return self.graph.add(name, getattr(ufunc, method), args, kwargs, scan=method == "reduce")

    def sum(self, *args, **kw):
        return self.graph.add("sum", _sum, (self, *args), kw, scan=True)

    def mean(self, *args, **kw):
        return self.graph.add("mean", _mean, (self, *args), kw, scan=True)

    def crossprod(self, *args, **kw):
        return self.graph.add("crossprod", _crossprod, (self, *args), kw, scan=True)

    def run(self):
        def read(node):
            if node.value is _missing:
                # Plain matrix edges can bypass input and transpose nodes.
                # Recreate these views if a fused operation declines.
                if node.name == "input":
                    return node.args[0]
                if self.fun is operator.matmul and node.name == "transpose" and node.args[0].name == "input":
                    return node.args[0].args[0].T
                raise ValueError("An operand changed after recording the operation.")
            return node.value

        try:
            self.value = self.fun(*_map(self.args, read), **_map(self.kw, read))
            # Name each demeaned column once so later sweeps refer to it
            # without expanding the previous arithmetic in their aggregates.
            if (self.name == "subtract" and len(self.args) == 2 and
                    isinstance(self.args[1], _Node) and self.args[1].name == "lookup"):
                from ._remote_columns import RemoteColumn
                if isinstance(self.value, RemoteColumn):
                    self.value = self.value.compute()
        except Exception as e:
            if hasattr(e, "add_note"):
                e.add_note(f"design_fuse() operation {self.number} ({self.name})")
            raise


class Scope(dict):
    """An empty design_fuse() is also a result dictionary and context manager."""

    def __init__(self, compress=False):
        from . import _plan

        self.planner = _plan
        self.compress = compress
        super().__init__()
        self.nodes = []
        self.records = []  # Flat operation records, also used on a retry.
        self.outside = _plan.Values()
        self.outputs = {}
        self.shared = {}
        self.closed = False
        self.thread = None

    def __enter__(self):
        if self.closed or active() is not None:
            raise RuntimeError("Use a fresh design_fuse() scope and do not nest scopes.")
        self.thread = threading.get_ident()
        self.token = _active.set(self)
        return self

    def __exit__(self, kind, error, tb):
        try:
            with suppress(ValueError):  # (a generator that opened the block in another context: `closed` ends it there)
                _active.reset(self.token)
            if kind is None and self.outputs:
                self.update(self.compute(self.outputs))
        finally:
            self.closed = True
            self.outputs.clear()
            self.shared.clear()
            self.outside = None
            for node in self.nodes:
                node.args, node.kw, node.value = (), {}, _missing
            self.nodes.clear()
            self.records.clear()

    def output(self, **values):
        """Request these named results at context exit."""
        if active() is not self or self.outputs.keys() & values.keys():
            raise ValueError("Give each output a unique name inside its design_fuse() block.")
        self.outputs.update(values)

    def input(self, value):
        """Include a plain array in the graph before its first operation."""
        return self.add("input", _same, (value,), {})

    def refs(self, values):
        refs = set()
        _references(values, self, refs)
        return sorted(refs)

    def add(self, name, fun, args, kw, scan=False):
        if self.closed:
            raise RuntimeError("Use the named outputs of a finished design_fuse() block.")
        if name == "sum" and not kw and len(args) == 1 and isinstance(args[0], _Node):
            from ._cell_gram import total

            result = total(self, args[0])
            if result is not None:
                return result
        refs = set()
        if _references((args, kw) if kw else args, self, refs) == 2:
            # Capture the structure of e.g. a list passed to stack. Replacing
            # a node later would disagree with the recorded dependencies.
            # Plain index lists and all arrays remain execution-time inputs.
            args, kw = _map((args, kw), lambda x: x)
        numbers, key = self.planner.record(self.outside, name, fun, args, kw, scan, sorted(refs))
        if key is not None and key in self.shared:
            return self.shared[key]
        node = _Node(self, name, fun, args, kw)
        self.nodes.append(node)
        self.records.extend(numbers)
        if key is not None:
            self.shared[key] = node
        return node

    def divide(self, x, y):
        if isinstance(x, _Node) and x.fun is operator.matmul and x.args and isinstance(y, _Node) and y.name == "getitem":
            from ._groups import GroupsT
            from ._remote_groups import RemoteGroupsT

            if isinstance(x.args[0], (GroupsT, RemoteGroupsT)):
                from ._sparse import divide

                return self.add("divide", divide, (x, y), {})
        if isinstance(y, _Node) and y.name == "lookup" and y.graph is self and not self.closed:
            from ._group_transform import transform

            result = transform(self, x, y)
            if result is not None:
                return result
            if not isinstance(x, _Node):
                return self.add("divide", _divide_entries, (x, y), {})
        return self.add("divide", operator.truediv, (x, y), {})

    def product(self, a, b):
        Design, Groups, TransposedMatrix, RemoteTransposed, RemoteColumn, RemoteColumnT, RemoteGroups = _operands()
        if (isinstance(a, _Node) and a.name == "transpose" and a.args[0] is b
                and b.name == "divide" and a.graph is self and not self.closed):
            from ._cell_gram import gram

            result = gram(self, b)
            if result is not None:
                return result
        if isinstance(a, _Node) and a.name == "transpose" and a.args[0] is b and b.name == "subtract":
            x, lookup = b.args
            if isinstance(lookup, _Node) and lookup.name == "lookup":
                g, means = lookup.args
                if isinstance(x, _Node) and x.name == "input":
                    x = x.args[0]
                if isinstance(g, Groups) and (isinstance(x, Design) or
                                              (type(x) is np.ndarray and x.ndim == 2 and x.dtype.kind in "fiu")):
                    return self.add("within_gram", _within, (x, g, means), {}, scan=True)
        lookup = isinstance(a, (Groups, RemoteGroups))
        scan = isinstance(a, (TransposedMatrix, RemoteTransposed, RemoteColumnT))
        scan = scan or (isinstance(a, RemoteColumn) and a._vec) or (isinstance(a, _Node) and a.name == "transpose")
        return self.add("lookup" if lookup else "matmul", operator.matmul, (a, b), {}, scan=scan)

    def _descriptions(self):
        about = self.outside.describe
        return [None if n.value is _missing else about(n.value, outside=False) for n in self.nodes]

    def _plan(self, state, values=None):
        """The stages and the steps of the block. `state` has the flags of each operation (XTX_OP_REQUESTED, ...)."""
        if not self.nodes:
            return (), []
        if self.outside.plain:
            self.outside.check_plain()
        if values is None:
            values = self._descriptions()
        stages, steps = _core.plan(self.records, state, self.outside.about, values)
        names = self.planner.STEP_NAMES
        steps = [(names[which], ids) for which, *ids in steps]
        if steps and steps[0][0] == "constant":
            for i in steps[0][1]:
                self.nodes[i].fun = self.planner._constant_varying
        return stages, steps

    def _state(self, value):
        roots = set(self.refs(value))
        return [(n.number in roots) + 2 * (n.value is not _missing) for n in self.nodes]

    def explain(self, value, *, details=False, analyze=False):
        """List operations and stages. Preview ready SQL with details, or run and cache with analyze."""
        stages, steps = self._plan(self._state(value))
        operations = [(n.number, n.name, s) for n, s in zip(self.nodes, stages)]
        if not (details or analyze):
            return operations
        from ._explain import explain

        return explain(self, value, operations, analyze, any(step in ("rows", "panel") for step, _ in steps))

    def compute(self, value):
        """Execute the dependencies of value now and cache the requested nodes."""
        if self.closed:
            raise RuntimeError("Use the named outputs of a finished design_fuse() block.")
        state = self._state(value)
        # Explicit evaluation can expose mutable array values. Existing
        # nodes stay cached, but newly recorded expressions must read the
        # current operands, even if the same arithmetic was seen earlier.
        self.shared.clear()
        if self.compress:
            from ._compressed_graph import compute

            stages, roots = self._plan(state)[0], {i for i, s in enumerate(state) if s & 1}
            token = _active.set(None)
            try:
                return compute(self, value, stages, roots)
            finally:
                _active.reset(token)
        # Only collect scores needed as outputs. Retain their SQL expressions
        # for lookups even after a Gram has used the downloaded array.
        scores = {}
        token = _active.set(None)
        running = executing.set(True)
        requested = requested_counts.set(())
        try:
            # What was computed before stays: the caller can ask for it again.
            kept = [s | s >> 1 & 1 for s in state]
            values = self._descriptions()
            while self._run(kept, values, scores):
                # Only a retry needs fresh done flags and newly computed descriptors.
                for i, n in enumerate(self.nodes):
                    if n.value is not _missing and not kept[i] & 2:
                        kept[i] |= 6
                        values[i] = self.outside.describe(n.value, outside=False)

            def read(n):
                # Once a transpose view escapes, its shape and strides can
                # change independently of the original array. Stop bypassing
                # it on subsequent requests for products of this input.
                if n.name == "transpose":
                    x = self.planner._transposed_input(n)
                    if self.planner._matrix(x):
                        i = self.outside.matrix(x)
                        self.outside.about[-1-i] = None
                n.value = _result(n.value, scores)
                return n.value

            return collect(value, read)
        finally:
            requested_counts.reset(requested)
            executing.reset(running)
            _active.reset(token)

    def _run(self, state, values, scores):
        """Follow one plan. True when the rest needs another one, with the values computed since."""
        from ._fuse import fuse
        from ._groups import GroupStatistics
        from ._remote_groups import _Grouped

        nodes, outside, planner = self.nodes, self.outside, self.planner

        def get(i):
            return outside.values[-1 - i] if i < 0 else nodes[i].value

        ready = set()
        for step, ids in self._plan(state, values)[1]:
            if step in ("rows", "panel", "gram", "predict", "copy", "diagonal", "selection", "contraction", "stream"):
                if step == "predict":
                    ans = planner.predict(ids, nodes, get)
                elif step == "selection":
                    ans = planner.selection(ids, get, nodes)
                elif step == "diagonal":
                    i, x, w = ids
                    d = get(x)
                    if d._dense is not None and not planner._bounded(d):
                        # A discarded off-diagonal could signal an exception.
                        # Keep NumPy's original multiplication on retry.
                        outside.about[-1-x] = None
                        return True
                    ans = {i: planner.gram_diagonal(d, weights=None if w == planner.NONE else get(w))}
                elif step == "copy":
                    ans = planner.copy(ids, get, nodes)
                else:
                    ans = getattr(planner, step)(ids, get)
                if ans is None:
                    # The rest of the plan needs these: run them apart.
                    own = ids[4:4 + ids[3]] if step == "panel" else ids[:{"rows": 3, "predict": 2}.get(step, 1)]
                    if step == "predict" and len(ids) == 3:
                        own = ids[:1]  # Keep the diagonal eligible for an independent stream.
                    if step == "selection":
                        # The full Gram needed for indexing can supply the diagonal too.
                        own = [i for i in ids[1:] if nodes[i].fun is operator.getitem]
                    if step == "rows":
                        own = (*own, *ids[12:12 + ids[11]])
                    for i in own:
                        if i >= 0:
                            # A failed stream can still contract a materialized left operand.
                            state[i] |= 32 if step == "stream" else 8
                    return True
                for i, x in ans.items():
                    if nodes[i].fun is np.diag or nodes[i].fun is np.diagonal:
                        # NumPy returns a read-only diagonal view.
                        x = x.view()
                        x.flags.writeable = False
                    nodes[i].value = x
            elif step == "again":
                return True
            elif step == "counts":
                requested_counts.set(tuple(nodes[i].args[0] for i in ids if nodes[i].name == "group_count"))
            elif step == "solve":
                answers = planner.solves(ids, nodes)
                if answers is None:
                    for i in ids:
                        nodes[i].run()
                else:
                    for i, value in zip(ids, answers):
                        nodes[i].value = value
            elif step == "call":
                nodes[ids[0]].run()
            elif step == "scores":
                for i, s in zip(ids[::2], ids[1::2]):
                    S = nodes[s].value
                    S = S.values if isinstance(S, GroupStatistics) else S
                    if isinstance(S, _Grouped):
                        S = _result(S, scores)
                        nodes[i].value = S.T @ S
                        ready.add(i)
            elif step == "together":
                fuse([nodes[i].run for i in ids if i not in ready])
            elif step == "drop":
                for i in ids:
                    nodes[i].value = _missing
                    values[i] = None
                    state[i] = state[i] & ~6 | 16
            elif step == "collect":
                for i in ids:
                    nodes[i].value = _result(nodes[i].value, scores)
        return False
