"""The operations of a block as numbers, for the planner of the C core (xtx_plan() in core/plan.c), which decides what to
run, in what order and in which pass over the rows, and the steps that compute several operations at once."""
from __future__ import annotations

import operator
from typing import Any

import numpy as np

from . import _core, _ops
from ._algebra import DesignColumns, DesignCombination, TransposedAlgebra, _bounded, _jspec
from ._design import Design, Transposed, _is_symmetric, design_statistic, quadratic_diagonal
from ._diagonals import gram_diagonal
from ._graph import _mean, _missing, _Node, _row_view, _same, _sum, _transpose, _values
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
        ("sign", np.sign.__call__), ("less", np.less.__call__), ("same", _same),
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
        if (isinstance(a, _Node) and type(b) in (Transposed, TransposedAlgebra)
                and type(b.design) in (Design, DesignCombination, DesignColumns)
                and not a.graph.compress):
            return "right_transpose", (a, b.design)
        return "product", args
    if name == "crossprod" and n == 1 and kw.keys() <= {"weights"}:
        w = kw.get("weights")
        return "gram", args if w is None else (*args, w)
    if fun is Design.sum.__wrapped__ and n in (1, 2) and kw.keys() <= ({"axis"} if n == 1 else set()):
        axis = args[1] if n == 2 else kw.get("axis", 0)
        if type(axis) is int and axis == 0:
            return "colsum", args[:1]
    if (fun is np.diag or fun is np.diagonal) and n == 1 and not kw and isinstance(args[0], _Node):
        if not args[0].graph.compress:
            return "diagonal", args
    if fun is gram_diagonal.__wrapped__ and n == 1 and kw.keys() <= {"weights"}:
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
    if fun is _values:
        # Only a grouped statistic exposes its numeric result via .values.
        # An ndarray has no such attribute and must raise on the host.
        return ("same", args) if args[0].name == "design_statistic" else None
    if fun is np.reshape and n == 2 and not kw:
        view = _row_view(args[1])
        return (view, args[:1]) if view else None
    if fun is operator.getitem:
        key = args[1]
        if isinstance(args[0], _Node) and not args[0].graph.compress and _gram_key(key, record=True) is not None:
            return "selection", args[:1]
        # (w[:, None])
        column = type(key) is tuple and len(key) == 2 and type(key[0]) is slice and key[0] == slice(None) and key[1] is None
        return ("column", args[:1]) if column else None
    if fun is np.linalg.solve and n == 2 and not kw and isinstance(args[0], _Node):
        return "solve", args
    if name == "expit" and n == 1 and not kw:
        from scipy.special import expit

        return (name, args) if fun == expit.__call__ else None
    return None


class Values:
    """The values from outside of a block, numbered -1, -2, ... by identity, and what the planner knows of each."""

    def __init__(self):
        self.values, self.about, self._numbers = [], [], {}
        self.plain = {}

    def matrix(self, x):
        """Give a plain input a second role as a dense reader, keeping its ordinary value."""
        if id(x) not in self.plain:
            # No conversion, labels or persistent value cache. A matrix used as a
            # response or a solve operand still has its original ndarray number.
            self.plain[id(x)] = self.number(Design(dense=x, names=[]))
        return self.plain[id(x)]

    def check_plain(self):
        # A changed layout or warning mode can invalidate an earlier lowering.
        # Decline the reader for the rest of this block. Full products require
        # no range scans and always use the original NumPy operands.
        under = np.geterr()["under"] != "ignore"
        for i in self.plain.values():
            d = self.values[-1-i]
            if under or not _matrix(d._dense) or d.shape != d._dense.shape:
                self.about[-1-i] = None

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
            about = self.describe(x)
            self.values.append(x)
            self.about.append(about)
            found = self._numbers[key] = -len(self.values)
        return found

    def describe(self, x, outside=True):
        """The current array header (read by the C planner), a fixed description, or None."""
        if type(x) is np.ndarray:
            return x
        if type(x) in (float, np.float64):
            return TYPE["double"], 0, 1, 1, 0, 0
        if type(x) is int:
            return (TYPE["integer"], 0, 1, 1, 0, 0) if abs(x) <= 2**53 else None
        if isinstance(x, np.integer):
            return TYPE["integer"], 0, 1, 1, 0, 0
        if not isinstance(x, (Design, DesignCombination, DesignColumns)) or not all(x.shape):
            return None
        if type(x) is Design and x._scale is None:
            kind = "dense"
            if x._structure is not None:
                numeric = all(c.kind == "n" for t in x._structure.terms for c in t.components)
                kind = "numeric" if numeric else "design"
            return TYPE[kind], 2, *x.shape, 0, 0
        if type(x) is Design and outside:
            return TYPE["scaled"], 2, *x.shape, self.number(x._unscaled()), self.number(x._scale)
        return TYPE["combined"], 2, *x.shape, 0, 0


def _matrix(x):
    return (type(x) is np.ndarray and x.ndim == 2 and x.dtype == np.float64 and all(x.shape)
            and x.flags.aligned and (x.flags.c_contiguous or x.flags.f_contiguous))


def _input(node):
    if type(node) is _Node and node.fun is _same and node.name == "input":
        return node.args[0]


def _transposed_input(node):
    if (isinstance(node, _Node) and node.fun in (_transpose, np.transpose)
            and len(node.args) == 1 and not node.kw):
        return _input(node.args[0])


def _array_product(values, a, b, scan):
    """Transparent input and transpose edges can be read directly during execution."""
    if not isinstance(a, _Node) or a.graph.compress:
        return None
    y = _input(b) if isinstance(b, _Node) else b
    x = _transposed_input(a)
    if _matrix(x):
        if y is x:
            return [KIND["gram"], 1, 1, values.matrix(x)]
        if type(y) is np.ndarray and y.dtype == np.float64:
            return [KIND["cross"], 1, 2, values.matrix(x), values.number(y)]
        if type(b) is _Node and b.fun is not _same:
            return [KIND["cross"], 1, 2, values.matrix(x), b.number]
    x = _input(a)
    if _matrix(x) and type(b) is _Node and b.fun is not _same:
        return [KIND["product"], int(scan), 2, values.matrix(x), b.number]
    if _matrix(x) and type(y) is np.ndarray and y.dtype == np.float64:
        return [KIND["product"], int(scan), 2, values.matrix(x), values.number(y)]
    x = _transposed_input(b)
    if _matrix(x) and a.fun is operator.matmul and _input(a.args[0]) is x:
        v = a.args[1]
        if (type(v) is _Node and v.fun is not _same) or _matrix(_input(v) if isinstance(v, _Node) else v):
            return [KIND["right_transpose"], 0, 2, a.number, values.matrix(x)]
    return None


def record(values, name, fun, args, kw, scan, refs):
    """The numbers of an operation: its kind, whether it sums over rows, and its inputs. Then the key that it shares
    with every operation that has the same result: one of a known kind on results and numbers, or the lookup of a
    result by group. Arrays from outside are not compared: they can change."""
    if fun is operator.matmul:
        row = _array_product(values, *args, scan)
        if row is not None:
            return row, None
    kind = _KINDS.get(fun)
    if kind is not None and not kw and len(args) == (2 if kind <= KIND["power"] or kind == KIND["less"] else 1):
        operands = args
    else:
        found = _lower(name, fun, args, kw)
        if found is None:
            return [KIND["host"], int(scan), len(refs), *refs], None
        kind, operands = KIND[found[0]], found[1]
    if kind == KIND["multiply"] and len(operands) == 2 and refs:
        # Only a proven single column may scale the rows of an ndarray.
        # The core checks its current rank and length before using this edge.
        a, b = operands
        if type(a) is _Node and type(b) is _Node and not a.graph.compress:
            if not _matrix(_input(a)):
                a, b = b, a
            x = _input(a)
            if _matrix(x):
                return [KIND["row_scale"], 0, 2, values.matrix(x), b.number], None
    inputs = [values.number(x) for x in operands]
    for i in refs:
        if i not in inputs:
            inputs.append(i)
    row = [kind, int(scan), len(inputs), *inputs]
    if not refs or kind in (KIND["selection"], KIND["solve"]):
        return row, None
    if kind != KIND["lookup"]:
        for i in inputs:
            if i < 0:
                v = values.about[-1 - i]
                if type(v) is not tuple or v[0] not in _NUMBERS or v[1]:
                    return row, None
    # (functions of one kind can differ: x.sum() is np.sum(x) for an array, but not for a design)
    return row, (fun, *row)


# ---- The steps that compute several operations. None when a kernel refuses the data. ----

def solves(ids, nodes):
    """Default real host solves with one matrix. A refusal preserves call and error order."""
    a = nodes[ids[0]].args[0].value
    if type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1]:
        return None
    rhs = []
    for i in ids:
        b = nodes[i].args[1]
        if isinstance(b, _Node):
            b = b.value
        if (type(b) is not np.ndarray or b.dtype != np.float64 or b.ndim not in (1, 2)
                or b.shape[0] != a.shape[0] or not b.size):
            return None
        rhs.append(b)
    if not _core.all_finite(a) or not all(_core.all_finite(b) for b in rhs):
        return None
    try:
        with np.errstate(all="raise"):
            x = np.linalg.solve(a, np.column_stack(rhs))
        if not _core.all_finite(x):
            return None
        out = []
        j = 0
        for b in rhs:
            k = j + (1 if b.ndim == 1 else b.shape[1])
            out.append(x[:, j:k].reshape(b.shape).copy())
            j = k
        return out
    except (MemoryError, FloatingPointError, np.linalg.LinAlgError):
        return None


def _vector(x):
    """A vector or a single column of numbers, as contiguous doubles."""
    return np.ascontiguousarray(x, dtype=np.float64).reshape(-1)


def _run_program(get, x, b, k, rest, **roots):
    from ._explain import tiled as note
    from ._tiled import tiled

    # Finite underflow in the compiled program cannot signal NumPy warnings.
    if np.geterr()["under"] != "ignore":
        return None
    inputs = [_vector(v) if isinstance(v, np.ndarray) else float(v) for v in map(get, rest[:k])]
    code = np.array(rest[k:], dtype=np.intc).reshape(-1, 3)
    ans = tiled(get(x), None if b == NONE else _vector(get(b)), code, inputs, **roots)
    if ans is not None:
        note()
    return ans


def panel(ids, get):
    """Share one numeric row panel among the requested outputs."""
    x, b, k, m, *rest = ids
    targets, kinds = rest[:m], rest[m:2*m]
    roots, dims = rest[2*m:3*m], rest[3*m:4*m]
    ans = _run_program(get, x, b, k, rest[4*m:], panel=np.array([kinds, roots], dtype=np.intc))
    if ans is None:
        return None
    return {i: v[:, None] if rank == 2 else v if rank else v[0]
            for i, v, rank in zip(targets, ans, dims)}


def rows(ids, get):
    """X' diag(h) X, X' g and a sum of expressions of the rows, in one pass."""
    gram, cross, total, x, b, g, h, value, ndim, logical, k, m, *rest = ids
    stores = np.array(rest[m:2*m], dtype=np.intc) if m else None
    ans = _run_program(get, x, b, k, rest[3*m:], g=g, h=h, total=value, panel=stores)
    if ans is None:
        return None
    A, B, s = ans[:3]
    out = {cross: B if ndim == 1 else B[:, None]}
    if m:
        for i, rank, v in zip(rest[:m], rest[2*m:3*m], ans[3]):
            out[i] = v if rank == 1 else v[:, None]
    if gram >= 0:
        out[gram] = A
    if total >= 0:
        out[total] = np.int64(s) if logical else np.float64(s)
    return out


def gram(ids, get):
    """Share design moments for X'WX, X'WY and any requested Y'WY."""
    gram, x, w, *rest = ids
    d = get(x)
    w = None if w == NONE else _vector(get(w))
    if not _bounded(d) or not d.structured or (w is not None and not _core.safe_product(w)):
        return None
    parts = list(zip(rest[::3], rest[1::3], rest[2::3]))
    ys = {y: get(y) for _, y, _ in parts}
    wanted = {y for _, y, own in parts if own}
    if wanted and np.geterr()["under"] != "ignore":
        return None  # Preserve NumPy's response product warnings and errors.
    ranges = {}
    at, start = {}, 0
    for y, v in ys.items():
        stop = start + (1 if v.ndim == 1 else v.shape[1])
        at[y] = start if v.ndim == 1 else slice(start, stop)
        if y in wanted:
            ranges[y] = start, stop - start
        start = stop
    if len(ys) == 1:
        Y = np.asfortranarray(next(iter(ys.values())), dtype=np.float64)
    else:
        Y = np.empty((d.n, start), dtype=np.float64, order="F")
        for y, v in ys.items():
            Y[:, at[y]] = v
    if not _core.safe_product(Y):
        return None
    result = _ops.gram(d, w, Y, tuple(ranges.values()))
    if result is None:
        return None
    G, rhs = result[:2]
    rhs_count = len(parts)
    if ranges:
        squares = dict(zip(ranges, result[2]))
        rhs_count -= sum(own for _, _, own in parts)
    out = {gram: G}
    for i, y, own in parts:
        if own:
            # Each square owns its storage. Only repeated readers need a copy.
            z = squares[y]
            if ys[y].ndim == 1:
                out[i] = z[0, 0]
            else:
                out[i] = z if y in wanted else z.copy(order="F")
                wanted.discard(y)
        else:
            block = rhs[:, at[y]]
            out[i] = block.copy(order="F") if rhs_count > 1 else block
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
        if x._scale is None and x.structured and not (_ops.quad_sparse_rows(x) and _is_symmetric(V)):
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


def _project(x, b, V):
    """Only project onto the columns active in this row. Keep both dots in product order."""
    cols = None
    if type(x) is DesignColumns:
        cols, x = x._cols, x._parent
        # The parent's product collapses repeats and sorts columns before
        # summing. For those cases contract its actual product instead.
        if np.any(cols[1:] <= cols[:-1]):
            return None
    if type(x) is DesignCombination and x._outer is not None:
        return None
    if type(x) is Design and x._scale is None and cols is None:
        if x._structure is None or not _core.contract_quad_sparse(x._core_design(), True):
            return None
        result = _core.contract_predict(x._core_design(), b, V, float(_ops.QUAD_CAP), n_threads(), True)
        if result is not None:
            return result
    return _core.rows_predict(_jspec(x, cols), b, V, n_threads())


def predict(ids, nodes, get):
    """X b and diag(X V X')."""
    fit, diagonal = ids[:2]

    def read(x):
        return unwrap(x.value if isinstance(x, _Node) else x)

    x, b = map(read, nodes[fit].args)
    projected = len(ids) == 3
    V = get(ids[2]) if projected else read(nodes[diagonal].args[1])
    if type(x) not in (Design, DesignCombination) and not (projected and type(x) is DesignColumns):
        return None
    if not _bounded(x):
        return None
    for v, shapes in ((b, ((x.p,), (x.p, 1))), (V, ((x.p, x.p),))):
        if type(v) is not np.ndarray or v.shape not in shapes or v.dtype.kind not in "fiu":
            return None
    column = b.ndim == 2
    b, V = _vector(b), np.asarray(V, dtype=np.float64)
    if not _core.safe_product(b) or not _core.safe_product(V):
        return None
    ans = _project(x, b, V) if projected else _predict(x, b, V)
    return ans and {fit: ans[0][:, None] if column else ans[0], diagonal: ans[1]}


def copy(ids, get, nodes):
    """The same Gram matrix as another operation, or its diagonal, in an array of its own."""
    i, source = ids
    G = get(source)
    if nodes[i].fun is operator.getitem:
        return {i: G[nodes[i].args[1]].copy()}
    if G.ndim == 2 and nodes[i].fun in (gram_diagonal.__wrapped__, np.diag, np.diagonal):
        G = G.diagonal()
        if not np.isfinite(G).all():
            return None
    return {i: G.copy(order="K")}


def stream(ids, get):
    """Consume a private D @ V block immediately, retaining its original arithmetic."""
    i, d, v = ids
    D, V = get(d), get(v)
    if type(D) not in (Design, DesignCombination, DesignColumns):
        return None
    if type(V) is not np.ndarray or V.shape != (D.p, D.p) or V.dtype.kind not in "fiu":
        return None
    if np.result_type(V.dtype, np.float64) != np.float64:
        return None
    if type(D) is not Design or D._scale is not None:
        if not _bounded(D) or not _core.safe_product(V):
            return None
        ans = _project(D, None, V)
        return None if ans is None else {i: ans[1]}
    x = D._dense
    if x is not None and not _matrix(x):
        return None
    # Streaming needs the term tables for a product, never the tables
    # for all pairs of terms required by a full structured Gram.
    if not (_bounded(D) if x is not None else D._verdict()):
        return None
    if x is not None:
        if not _matrix(V):
            V = np.asfortranarray(V, dtype=np.float64)
        result = _core.dense_quad(x, V, D._threads())
    else:
        V = np.asfortranarray(V, dtype=np.float64)
        if not _core.safe_product(V):
            return None
        ans = _project(D, None, V)
        result = ans[1] if ans is not None else _core.contract_mult(D._core_design(), V, D._threads(), True)
    return None if result is None else {i: result}


def contraction(ids, get):
    """The matching row dots of M @ D.T, keeping the written left operand intact."""
    i, m, d = ids
    M, D = get(m), get(d)
    if type(D) not in (Design, DesignCombination, DesignColumns):
        return None
    # A vector would make np.diag construct a matrix. Preserve the original
    # dispatch and errors for nonstandard arrays and unsafe off-diagonal dots.
    if (type(M) is not np.ndarray or M.ndim != 2 or M.dtype != np.float64 or
            M.shape[1] != D.p or not _bounded(D) or not _core.safe_product(M)):
        return None
    n = min(len(M), D.n)
    out = np.empty(n)
    step = _core.block_rows(D.p)
    for start in range(0, n, step):
        stop = min(start + step, n)
        block = D._fill_rows(start, stop) if type(D) is Design else np.asarray(D[start:stop])
        np.einsum("ij,ij->i", M[start:stop], block, out=out[start:stop])
    return {i: out}


def _column_index(k, record):
    """Position-only selectors. Defer bounds, broadcasting and mutable values until execution."""
    if type(k) is int or isinstance(k, np.integer):
        return True
    if type(k) is slice:
        return all(v is None or type(v) is int or isinstance(v, np.integer)
                   for v in (k.start, k.stop, k.step))
    if type(k) is np.ndarray:
        return k.dtype.kind in "iu" or (k.ndim == 1 and k.dtype.kind == "b")
    return type(k) in (list, tuple) and (record or all(type(v) in (int, bool) or isinstance(v, np.integer) for v in k))


def _gram_key(key, record=False):
    pair = key if type(key) is tuple else (key,)
    if len(pair) == 1:
        pair = (*pair, slice(None))
    if len(pair) != 2 or not all(_column_index(k, record) for k in pair):
        return None
    # A missing axis requests an entire row or column. Let the host handle a full matrix.
    pair = tuple(None if type(k) is slice and k.start is k.stop is k.step is None else k for k in pair)
    return pair if any(k is not None for k in pair) else None


def _rectangle(positions, a, b):
    """Separate Cartesian selectors from paired advanced indices before broadcasting."""
    if type(a) is slice or type(b) is slice:
        i, j = positions[(a,)], positions[(b,)]
        if np.ndim(i) == np.ndim(j) == 1:
            return i, j
    elif (type(a) is np.ndarray and type(b) is np.ndarray and a.ndim == b.ndim == 2
          and a.shape[1] == b.shape[0] == 1):
        return positions[a[:, 0]], positions[b[0]]
    return None


def selection(ids, get, nodes):
    """Share columns, distinct cell pairs and any diagonal supplied by their moments."""
    from ._algebra import _core_design, _gram_sel

    x = get(ids[0])
    p = x.p
    dense = x._structure is None
    if not dense and not x._verdict():
        return None

    def strategy(nr, nc, whole=False):
        return _core.selection_strategy(x.n, p, nr, nc, whole, dense, not dense and x.structured)

    def project(route, u, v):
        if route == "empty":
            return np.empty((p if u is None else len(u), len(v)))
        if route == "product":
            if dense:
                left = x._dense if u is None else x._dense[:, u]
                return left.T @ x._dense[:, v]
            e = np.zeros(p)
            e[v] = 1.
            return (x.T @ (x @ e))[:, None]
        if route == "pairs":
            rows = positions if u is None else u
            coords = np.empty((2, len(rows), len(v)), dtype=np.int32)
            coords[0] = rows[:, None]
            coords[1] = v
            result = _core.gram_pairs(_core_design(x), coords.reshape(2, -1), n_threads(), True)
            return result.reshape(len(rows), len(v))
        return _gram_sel(x, u, cy=v)

    axes, pairs, answers = {}, {}, {}
    rectangle = None
    positions = np.arange(p)
    diagonal = ids[-1] if nodes[ids[-1]].fun in (np.diag, np.diagonal, gram_diagonal.__wrapped__) else None
    readers = ids[1:] if diagonal is None else ids[1:-1]
    for i in readers:
        key = _gram_key(nodes[i].args[1])
        if key is None:
            return None
        a, b = key
        try:
            if a is None or b is None:
                axes[i] = (b is None, positions[(b if a is None else a,)])
            else:
                rect = _rectangle(positions, a, b)
                if rect is not None:
                    u, ia = np.unique(rect[0], return_inverse=True)
                    v, ib = np.unique(rect[1], return_inverse=True)
                    route = strategy(len(u), len(v))
                    if route == "full":
                        return None
                    if len(readers) == 1 and (route != "pairs" or diagonal is None):
                        rectangle = i, route, u, v, ia, ib
                        continue
                # Zero-stride views let NumPy interpret mixed slices, masks,
                # paired indexing and Cartesian np.ix_ without a p by p grid.
                rows = np.broadcast_to(positions[:, None], (p, p))
                pairs[i] = rows[key], rows.T[key]
        except (IndexError, ValueError, OverflowError):
            return None

    if axes:
        wanted = np.unique(np.concatenate([np.ravel(k) for _, k in axes.values()]))
        route = strategy(p, len(wanted), True)
        if route == "full":
            return None
    if dense and not _bounded(x):
        return None
    if rectangle is not None:
        i, route, u, v, ia, ib = rectangle
        answers[i] = project(route, u, v)[np.ix_(ia, ib)]
    if axes:
        c = project(route, None, wanted)
        # Column positions in the compact result, including duplicates.
        slot = np.full(p, -1, dtype=np.intp)
        slot[wanted] = np.arange(len(wanted))
        for i, (row, k) in axes.items():
            answers[i] = c.T[slot[k]] if row else c[:, slot[k]]
    if pairs:
        a, b = (np.concatenate([np.ravel(z[k]) for z in pairs.values()]) for k in (0, 1))
        if axes or not a.size:
            values = np.empty(len(a))
        if axes:
            left = slot[a] >= 0
            right = ~left & (slot[b] >= 0)
            values[left] = c[b[left], slot[a[left]]]
            values[right] = c[a[right], slot[b[right]]]
            missing = ~(left | right)
            a, b = a[missing], b[missing]
        if a.size:
            # NumPy resolved the selectors against positions in [0, p).
            # The native call compacts symmetric pairs and restores order.
            if max(p, a.size) > np.iinfo(np.int32).max:
                return None
            coords = np.asarray((a, b), dtype=np.int32)
            # When pairwise moment tables exceed the existing workspace
            # budget, the row kernel can still gather sparse pairs directly.
            if x._structure is None:
                design = np.require(x._dense, dtype=np.float64, requirements="A")
                selected = _core.gram_pairs(design, coords, n_threads())
            elif diagonal is not None and x.structured:
                selected, diag = _core.gram_pairs(_core_design(x), coords, n_threads(), True, True)
                if diag is not None:
                    if not _core.all_finite(diag):
                        return None  # A selected entry can also read this diagonal.
                    answers[diagonal] = diag
            else:
                selected = _core.gram_pairs(_core_design(x), coords, n_threads(), x.structured)
            if axes:
                values[missing] = selected
            else:
                values = selected
        start = 0
        for i, (a, _) in pairs.items():
            answers[i] = values[start:start+a.size].reshape(a.shape)[()]
            start += a.size
    # Dense and sparse pair paths, empty requests and fully cached axes
    # leave the original single-design diagonal computation available.
    if diagonal is not None and diagonal not in answers:
        answers[diagonal] = gram_diagonal(x)
    return answers
