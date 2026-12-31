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
        if (isinstance(a, _Node) and type(b) is Transposed and type(b.design) is Design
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
    if fun is operator.getitem:
        key = args[1]
        if isinstance(args[0], _Node) and not args[0].graph.compress:
            pair = key if type(key) is tuple else (key, slice(None))
            if (len(pair) == 2 and any(type(k) is int for k in pair) and
                    all(type(k) is int or (type(k) is slice and k.start is k.stop is k.step is None) for k in pair)):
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
            kind = "dense"
            if x._structure is not None:
                numeric = all(c.kind == "n" for t in x._structure.terms for c in t.components)
                kind = "numeric" if numeric else "design"
            return TYPE[kind], 2, *x.shape, 0, 0
        if type(x) is Design and outside:
            return TYPE["scaled"], 2, *x.shape, self.number(x._unscaled()), self.number(x._scale)
        return TYPE["combined"], 2, *x.shape, 0, 0


def record(values, name, fun, args, kw, scan, refs):
    """The numbers of an operation: its kind, whether it sums over rows, and its inputs. Then the key that it shares
    with every operation that has the same result: one of a known kind on results and numbers, or the lookup of a
    result by group. Arrays from outside are not compared: they can change."""
    kind = _KINDS.get(fun)
    if kind is not None and not kw and len(args) == (2 if kind <= KIND["power"] or kind == KIND["less"] else 1):
        operands = args
    else:
        found = _lower(name, fun, args, kw)
        if found is None:
            return [KIND["host"], int(scan), len(refs), *refs], None
        kind, operands = KIND[found[0]], found[1]
    inputs = [values.number(x) for x in operands]
    inputs += [i for i in refs if i not in inputs]
    row = [kind, int(scan), len(inputs), *inputs]
    if kind == KIND["selection"]:
        return row, None  # selectors remain in the host node
    outside = [values.about[-1 - i] for i in inputs if i < 0]
    if kind == KIND["solve"] or len(outside) == len(inputs) or (kind != KIND["lookup"] and
                                       not all(v and v[0] in _NUMBERS and not v[1] for v in outside)):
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
    if nodes[i].fun is operator.getitem:
        return {i: G[nodes[i].args[1]].copy()}
    if G.ndim == 2 and nodes[i].fun in (gram_diagonal.__wrapped__, np.diag, np.diagonal):
        G = G.diagonal()
        if not np.isfinite(G).all():
            return None
    return {i: G.copy(order="K")}


def contraction(ids, get):
    """The matching row dots of M @ D.T, keeping the written left operand intact."""
    i, m, d = ids
    M, D = get(m), get(d)
    # A vector would make np.diag construct a matrix. Preserve the original
    # dispatch and errors for nonstandard arrays and unsafe off-diagonal dots.
    if (type(M) is not np.ndarray or M.ndim != 2 or M.dtype != np.float64 or
            M.shape[1] != D.p or not _bounded(D) or not _core.safe_product(M)):
        return None
    n = min(len(M), D.n)
    out = np.empty(n)
    for start, stop, block in _ops.dense_chunks(D):
        stop = min(stop, n)
        np.vecdot(M[start:stop], block[:stop-start], out=out[start:stop])
        if stop == n:
            break
    return {i: out}


def selection(ids, get, nodes):
    """Gather scalar rows, columns and cells without building the parent Gram."""
    from ._algebra import _gram_sel

    x = get(ids[0])
    # Keep host overflow and invalid-operation behavior, even outside the slice.
    if not _bounded(x):
        return None
    keys = {}
    for i in ids[1:]:
        key = nodes[i].args[1]
        a, b = key if type(key) is tuple else (key, slice(None))
        if any(type(k) is int and not -x.p <= k < x.p for k in (a, b)):
            return None
        keys[i] = tuple(k % x.p if type(k) is int else None for k in (a, b))
    # The same symmetric column satisfies either orientation. For a
    # single axis use the design's native vector kernels without building
    # a matrix of basis vectors or making a pass per selected column.
    axes = list(dict.fromkeys(b if a is None else a for a, b in keys.values()
                              if a is None or b is None))
    columns = {}
    if len(axes) == 1:
        j = axes[0]
        if x._structure is None:
            columns[j] = x._dense.T @ x._dense[:, j]
        else:
            e = np.zeros(x.p)
            e[j] = 1.
            columns[j] = x.T @ (x @ e)
    elif axes:
        c = _gram_sel(x, None, cy=axes)
        columns = {b: c[:, j] for j, b in enumerate(axes)}
    answers = {}
    cells = {}
    for i, (a, b) in keys.items():
        if a is None or b is None:
            answers[i] = columns[b if a is None else a].view()
        elif b in columns:
            answers[i] = columns[b][a]
        elif a in columns:
            answers[i] = columns[a][b]
        else:
            key = min(a, b), max(a, b)
            if key not in cells:
                cells[key] = _gram_sel(x, [a], cy=[b])[0, 0]
            answers[i] = cells[key]
    return answers
