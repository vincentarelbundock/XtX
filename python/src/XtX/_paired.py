"""Local graph rewrites for products sharing a design and a pass over its rows."""
from __future__ import annotations

import operator
from typing import Any

import numpy as np

from . import _core, _ops
from ._algebra import DesignColumns, DesignCombination, TransposedAlgebra, _bounded, _jspec
from ._design import Design, Transposed, _is_symmetric, quadratic_diagonal
from ._diagonals import gram_diagonal
from ._graph import _Node, _missing
from ._numpy import unwrap
from ._options import n_threads


def _normal_equations(x: Design, Y: np.ndarray, w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """X'WX and X'WY for an unscaled structured design and safe operands."""
    p = x.p
    G = _ops.gram(x, w, Y)
    return G[:p, :p].copy(order="F"), G[:p, p:].copy(order="F")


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
            ans = _core.contract_predict(x.n, x.p, x._core_terms(), b, V, float(_ops.QUAD_CAP), n_threads())
            if ans is not None and _core.all_finite(ans[0]) and _core.all_finite(ans[1]):
                return ans
    outer = None
    if isinstance(x, DesignCombination) and x._outer is not None:
        if x._fold(V) and x._fold(b):
            outer = x._outer
        else:
            x = x._distributed()
    xb, q = _core.rows_predict(x.n, _jspec(x, None), b, V, n_threads())
    return (xb, q) if outer is None else (outer * xb, outer**2 * q)


def _value(x):
    if isinstance(x, _Node):
        return x.args[0] if x.name == "input" else x.value
    return x


def _array(x):
    return type(x) is np.ndarray and x.dtype == np.float64


def _response(rhs, w):
    """Recover Y only for a proven rowwise product with exactly the Gram weights."""
    if w is None:
        return _value(rhs)
    if not isinstance(rhs, _Node) or rhs.fun is not operator.mul:
        return None
    for a, b in (rhs.args, rhs.args[::-1]):
        y = _value(b)
        if not _array(y):
            continue
        if y.ndim == 1 and _value(a) is w:
            return y
        if y.ndim == 2 and isinstance(a, _Node) and a.fun is operator.getitem:
            key = a.args[1]
            if (_value(a.args[0]) is w and type(key) is tuple and len(key) == 2 and
                    type(key[0]) is slice and key[0] == slice(None) and key[1] is None):
                return y
    return None


def _gram_request(node):
    """Identify intrinsic local Grams by design and weight identity, never equality."""
    if node.fun is operator.matmul and type(node.args[0]) in (Transposed, TransposedAlgebra):
        d, y = node.args[0].design, unwrap(node.args[1])
        if y is d:
            return d, None
        if type(d) is Design and isinstance(y, _Node) and y.fun is operator.mul:
            a, b = y.args
            if unwrap(a) is d or unwrap(b) is d:
                w = _value(b if unwrap(a) is d else a)
                if _array(w) and w.shape in ((d.n,), (d.n, 1)):
                    return d, w
    elif node.name in ("crossprod", "gram_diagonal") and len(node.args) == 1 and node.kw.keys() <= {"weights"}:
        d = unwrap(node.args[0])
        if type(d) in (Design, DesignColumns, DesignCombination) and (
                node.fun is gram_diagonal.__wrapped__ or
                node.fun is getattr(type(d).crossprod, "__wrapped__", None)):
            return d, _value(node.kw.get("weights"))


def normal_pairs(nodes, tiled):
    """Assign augmented products and defer copies from a requested full Gram."""
    grams, diagonals, responses, copies = {}, {}, {}, {}
    for node in (*tiled, *nodes):
        request = _gram_request(node)
        if request is not None:
            d, w = request
            key = id(d), id(w)
            if node.fun is gram_diagonal.__wrapped__:
                diagonals.setdefault(key, []).append(node)
            else:
                if key not in grams:
                    grams[key] = d, w, []
                grams[key][2].append(node)
        elif node.value is _missing and node.fun is operator.matmul and type(node.args[0]) is Transposed:
            d = node.args[0].design
            responses.setdefault(id(d), []).append(node)
    # Pair weighted products first. A preweighted response can also be
    # treated as an ordinary response by a separate unweighted Gram.
    for key, (d, w, group) in sorted(grams.items(), key=lambda item: item[1][1] is None):
        if len(group) == 1 and key not in diagonals and id(d) not in responses:
            continue
        if not d.n or not d.p or not _bounded(d):
            continue
        if w is not None:
            if not _array(w) or w.shape not in ((d.n,), (d.n, 1)) or not _core.safe_product(w):
                continue
        gram = group[0]
        for other in group[1:]:
            if other.value is _missing:
                copies[other.number] = other, gram
        for diag in diagonals.get(key, ()):
            copies[diag.number] = diag, gram
        if (gram.value is not _missing or id(d) not in responses or type(d) is not Design
                or d._scale is not None or not d.structured or (w is not None and w.ndim != 1)):
            continue
        parts, width = [], 0
        for node in responses[id(d)]:
            if node.value is not _missing:
                continue
            y = _response(node.args[1], w)
            if not _array(y) or y.ndim not in (1, 2) or len(y) != d.n:
                continue
            k = 1 if y.ndim == 1 else y.shape[1]
            # Avoid forming a large Y'Y block solely to extract X'Y.
            if not k or width + k > max(8, d.p) or not _core.safe_product(y):
                continue
            parts.append((node, y, width, width + k))
            width += k
        if not parts:
            continue
        if len(parts) == 1:
            Y = np.asfortranarray(parts[0][1].reshape(d.n, width))
        else:
            Y = np.empty((d.n, width), order="F")
            for _, y, i, j in parts:
                Y[:, i:j] = y.reshape(d.n, j - i)
        gram.value, b = _normal_equations(d, Y, None if w is None else np.ascontiguousarray(w))
        for node, y, i, j in parts:
            node.value = b[:, i] if y.ndim == 1 else b[:, i:j]
    return copies


def finish_grams(copies):
    """Separate requests retain independent writable arrays, including diagonals."""
    for node, source in copies.values():
        if node.fun is gram_diagonal.__wrapped__:
            node.value = source.value.diagonal().copy()
        else:
            node.value = source.value.copy(order="K")


def prediction_pairs(nodes):
    """Pair X b and diag(X V X') at the same stage without changing shapes."""
    predictions, diagonals = {}, {}
    for node in nodes:
        if node.kw or len(node.args) != 2:
            continue
        if node.fun is operator.matmul:
            x = node.args[0]
            if type(x) in (Design, DesignCombination):
                predictions[id(x)] = x, node
        elif node.fun is quadratic_diagonal.__wrapped__:
            diagonals[id(unwrap(node.args[0]))] = node
    for key in predictions.keys() & diagonals.keys():
        x, pred = predictions[key]
        diag = diagonals[key]
        b, V = _value(pred.args[1]), _value(diag.args[1])
        if (not x.n or not x.p or not _array(b) or b.shape not in ((x.p,), (x.p, 1))
                or not _array(V) or V.shape != (x.p, x.p)
                or not _core.safe_product(b) or not _core.safe_product(V) or not _bounded(x)):
            continue
        ans = _predict(x, b.reshape(-1), V)
        if ans is None:
            continue
        xb, diag.value = ans
        pred.value = xb if b.ndim == 1 else xb[:, None]
