"""Scoped algebra. Hosts hold operands, the shared core schedules live nodes."""

from __future__ import annotations

import operator
from contextvars import ContextVar
from functools import wraps

import numpy as np

from . import _core

_active = ContextVar("xtx_graph", default=None)
requested_counts = ContextVar("xtx_requested_counts", default=())
executing = ContextVar("xtx_executing", default=None)
_missing = object()


def record(fun):
    """Entry points on ordinary XtX objects. Outside a block dispatch as usual."""
    @wraps(fun)
    def call(*args, **kw):
        graph = _active.get()
        if graph is None:
            return fun(*args, **kw)
        name = fun.__name__
        if name == "__matmul__":
            return graph.product(*args)
        if name == "__sub__":
            return graph.add("subtract", operator.sub, args, kw)
        if name == "__mul__":
            return graph.add("multiply", operator.mul, args, kw)
        return graph.add(name, fun, args, kw, scan=name in
                         ("crossprod", "design_statistic", "design_products", "mean", "sum", "min", "max"))
    return call


def _map(x, visit):
    if isinstance(x, _Node):
        return visit(x)
    if type(x) in (tuple, list):
        return type(x)(_map(y, visit) for y in x)
    if type(x) is dict:
        return {k: _map(v, visit) for k, v in x.items()}
    return x


def _result(x):
    from ._groups import GroupStatistics
    from ._remote_groups import _Grouped, _Counts

    if isinstance(x, (_Grouped, _Counts)):
        return np.asarray(x)
    if isinstance(x, GroupStatistics) and isinstance(x.values, _Grouped):
        return GroupStatistics(x.to_numpy(), x.columns, x.levels)
    return x


def _within(x, g, means):
    """Consume only a block of centered rows at a time. No cancellation-prone
    subtraction of two Gram matrices, even with a large common offset."""
    from ._design import Design

    m = np.asarray(means, dtype=float)
    if m.shape != (g.G, x.shape[1]) or x.shape[0] != g.n:
        z = np.asarray(x) - g @ m
        return z.T @ z
    width = x.shape[1]
    out = np.zeros((width, width))
    step = _core.block_rows(width, True)
    for start in range(0, g.n, step):
        stop = min(start + step, g.n)
        block = x._fill_rows(start, stop) if isinstance(x, Design) else x[start:stop]
        codes = g.codes[start:stop]
        z = block - m[codes - 1]
        z[codes == 0] = np.nan
        out += z.T @ z
    return out


def _normal_pairs(nodes):
    """Use the augmented Gram kernel for independent X'X and X'y requests."""
    from ._design import Design, Transposed
    from ._numpy import unwrap
    from ._products import _normal_equations

    grams, responses = {}, {}
    for node in nodes:
        if node.kw:
            continue
        if node.name == "crossprod" and len(node.args) == 1 and isinstance(node.args[0], Design):
            grams[id(node.args[0])] = node
        elif node.name == "matmul" and isinstance(node.args[0], Transposed):
            d, y = node.args[0].design, unwrap(node.args[1])
            if y is d:
                grams[id(d)] = node
            elif (type(y) is np.ndarray and y.dtype == np.float64 and y.shape == (d.n,)
                  and d.structured and d._scale is None and d._can_fold_scale(y)):
                responses[id(d)] = (node, d, y)
    for key in grams.keys() & responses.keys():
        rhs, d, y = responses[key]
        grams[key].value, b = _normal_equations(d, np.asfortranarray(y[:, None]), None)
        rhs.value = b[:, 0]


def _shared_solves(nodes):
    """Use one factorization for ready, plain double-precision solves with the same matrix."""
    groups = {}
    for n in nodes:
        if n.kw or n.fun not in (np.linalg.solve, np.linalg.inv) or not n.args or not isinstance(n.args[0], _Node):
            continue
        a = n.args[0].value
        if type(a) is not np.ndarray or a.ndim != 2 or a.shape[0] != a.shape[1] or a.dtype != np.float64:
            continue
        if n.fun is np.linalg.solve:
            b = n.args[1]
            if isinstance(b, _Node):
                b = b.value
            if type(b) is not np.ndarray or b.ndim not in (1, 2) or b.shape[0] != len(a) or b.dtype != np.float64:
                continue
        else:
            b = None
        groups.setdefault(n.args[0].index, []).append((n, b))
    for pairs in groups.values():
        if len(pairs) < 2:
            continue
        a = pairs[0][0].args[0].value
        rhs = np.column_stack([np.eye(len(a)) if b is None else b for n, b in pairs])
        solutions = np.linalg.solve(a, rhs)
        offset = 0
        for n, b in pairs:
            if b is not None and b.ndim == 1:
                n.value = solutions[:, offset].copy()
                offset += 1
            else:
                width = len(a) if b is None else b.shape[1]
                n.value = solutions[:, offset:offset + width].copy()
                offset += width


class _Node(np.lib.mixins.NDArrayOperatorsMixin):
    __array_priority__ = 1000

    def __init__(self, graph, name, fun, args, kw, scan):
        self.graph, self.index = graph, len(graph.nodes)
        self.name, self.fun, self.args, self.kw, self.scan = name, fun, args, kw, scan
        self.value = _missing
        self.deps = graph.refs((args, kw))

    @property
    def T(self):
        return self.graph.add("transpose", operator.attrgetter("T"), (self,), {})

    @property
    def values(self):
        return self.graph.add("values", operator.attrgetter("values"), (self,), {})

    @property
    def shape(self):
        if self.name == "crossprod" and not self.kw and len(self.args) == 1:
            p = self.args[0].shape[1]
            return (p, p)
        if self.name in ("input", "inv"):
            return self.args[0].shape
        if self.name == "transpose":
            return self.args[0].shape[::-1]
        if self.name == "solve" and len(self.args) == 2:
            return self.args[1].shape
        if self.name in ("matmul", "lookup") and all(hasattr(x, "shape") for x in self.args):
            left, right = (x.shape for x in self.args)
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
        # Keep the grouping's division by its counts in SQL.
        return self.graph.add("divide", operator.truediv, (self, other), {})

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

    def __repr__(self):
        if self.graph.closed:
            return "<finished design_fuse() operation>"
        return repr(self.graph.compute(self))

    def __bool__(self):
        return bool(self.graph.compute(self))

    def __array_function__(self, func, types, args, kwargs):
        if kwargs.get("out") is not None:
            raise TypeError("Use compute() before writing into an output array.")
        return self.graph.add(func.__name__, func, args, kwargs, scan=func in (np.sum, np.mean, np.dot))

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method == "at" or kwargs.get("out") is not None:
            raise TypeError("Use compute() before mutating an array.")
        if ufunc is np.matmul and method == "__call__" and not kwargs:
            return self.graph.product(*args)
        return self.graph.add(ufunc.__name__, getattr(ufunc, method), args, kwargs, scan=method == "reduce")

    def sum(self, *args, **kw):
        return self.graph.add("sum", lambda x, *a, **k: x.sum(*a, **k), (self, *args), kw, scan=True)

    def mean(self, *args, **kw):
        return self.graph.add("mean", lambda x, *a, **k: x.mean(*a, **k), (self, *args), kw, scan=True)

    def crossprod(self, *args, **kw):
        return self.graph.add("crossprod", lambda x, *a, **k: x.crossprod(*a, **k), (self, *args), kw, scan=True)

    def run(self):
        def read(node):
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
                e.add_note(f"design_fuse() operation {self.index} ({self.name})")
            raise


class Scope(dict):
    """An empty design_fuse() is also a result dictionary and context manager."""

    def __init__(self):
        super().__init__()
        self.nodes = []
        self.outputs = {}
        self.shared = {}
        self.closed = False

    def __enter__(self):
        if self.closed or _active.get() is not None:
            raise RuntimeError("Use a fresh design_fuse() scope and do not nest scopes.")
        self.token = _active.set(self)
        return self

    def __exit__(self, kind, error, tb):
        _active.reset(self.token)
        try:
            if kind is None:
                self.update(self.compute(self.outputs))
        finally:
            self.closed = True
            self.outputs.clear()
            self.shared.clear()
            for node in self.nodes:
                node.args, node.kw, node.value = (), {}, _missing
            self.nodes.clear()

    def output(self, **values):
        """Request these named results at context exit."""
        if _active.get() is not self or self.outputs.keys() & values.keys():
            raise ValueError("Give each output a unique name inside its design_fuse() block.")
        self.outputs.update(values)

    def input(self, value):
        """Include a plain array in the graph before its first operation."""
        return self.add("input", lambda x: x, (value,), {})

    def refs(self, values):
        refs = set()

        def visit(node):
            if node.graph is not self:
                raise ValueError("An operand belongs to another design_fuse() scope.")
            refs.add(node.index)

        _map(values, visit)
        return sorted(refs)

    def add(self, name, fun, args, kw, scan=False):
        if self.closed:
            raise RuntimeError("Use the named outputs of a finished design_fuse() block.")
        # Repeated pure expressions with node inputs and scalar constants.
        # Do not hash, compare or copy mutable data arrays.
        key = None
        if (not kw and name in ("power", "multiply", "subtract", "add", "transpose", "inv", "sum", "mean")
                and args and isinstance(args[0], _Node) and
                all(isinstance(a, _Node) or type(a) in (float, int) for a in args)):
            key = name, tuple(id(a) if isinstance(a, _Node) else (type(a), repr(a)) for a in args)
            if key in self.shared:
                return self.shared[key]
        node = _Node(self, name, fun, args, kw, scan)
        self.nodes.append(node)
        if key is not None:
            self.shared[key] = node
        return node

    def product(self, a, b):
        from ._design import Design
        from ._groups import Groups
        from ._numpy import TransposedMatrix
        from ._remote import RemoteTransposed
        from ._remote_columns import RemoteColumn, RemoteColumnT
        from ._remote_groups import RemoteGroups
        from ._remote_scaled import RemoteScaledTransposed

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
        scan = isinstance(a, (TransposedMatrix, RemoteTransposed, RemoteScaledTransposed, RemoteColumnT))
        scan = scan or (isinstance(a, RemoteColumn) and a._vec) or (isinstance(a, _Node) and a.name == "transpose")
        return self.add("lookup" if lookup else "matmul", operator.matmul, (a, b), {}, scan=scan)

    def _plan(self, roots):
        records = []
        for node in self.nodes:
            pending = node.value is _missing
            deps = node.deps if pending else []
            records.extend([int(node.scan and pending) + 2 * (node.index in roots), len(deps), *deps])
        return _core.graph_stages(len(self.nodes), np.asarray(records, dtype=np.intc))

    def explain(self, value):
        """The operations and stages required for value. A negative stage means unused."""
        stages = self._plan(set(self.refs(value)))
        return [(n.index, n.name, int(s)) for n, s in zip(self.nodes, stages)]

    def compute(self, value):
        """Execute the dependencies of value now and cache the requested nodes."""
        from ._fuse import fuse

        if self.closed:
            raise RuntimeError("Use the named outputs of a finished design_fuse() block.")
        roots = set(self.refs(value))
        stages = self._plan(roots)
        batches = {}
        uses = [0] * len(self.nodes)
        for n, stage in zip(self.nodes, stages):
            if stage >= 0 and n.value is _missing:
                batches.setdefault(int(stage), []).append(n)
                for dep in n.deps:
                    uses[dep] += 1
            elif n.value is not _missing:
                roots.add(n.index)
        # Terminal counts can be supplied by a grouped Gram or a join.
        counts = [n for batch in batches.values() for n in batch
                  if n.name == "group_count" and not uses[n.index]]
        if counts:
            for stage, batch in batches.items():
                batches[stage] = [n for n in batch if n.name != "group_count" or uses[n.index]]
        requested = requested_counts.set(tuple(n.args[0] for n in counts))
        token = _active.set(None)
        running = executing.set(True)
        try:
            for stage, nodes in sorted(batches.items()):
                if stage % 2:
                    _normal_pairs(nodes)
                    fuse([n.run for n in nodes if n.value is _missing])
                else:
                    _shared_solves(nodes)
                for n in nodes:
                    if n.value is _missing:
                        n.run()
                    for dep in n.deps:
                        uses[dep] -= 1
                        if not uses[dep] and dep not in roots:
                            self.nodes[dep].value = _missing
            if counts:
                for i in roots:
                    n = self.nodes[i]
                    if n.value is not _missing:
                        n.value = _result(n.value)
                for n in counts:
                    n.run()

            def collect(n):
                n.value = _result(n.value)
                return n.value

            return _map(value, collect)
        finally:
            requested_counts.reset(requested)
            executing.reset(running)
            _active.reset(token)
