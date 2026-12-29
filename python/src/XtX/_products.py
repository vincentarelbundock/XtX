"""Products of a design requested together, and the losses of its rows (R: r/R/design_eval.R and r/R/row_kernel.R)."""

from __future__ import annotations

from ._graph import record

import inspect
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ._numpy import as_row_scale, unwrap
from . import _core, _ops, _rows
from ._algebra import DesignColumns, DesignCombination, _Algebra, _bounded, _jspec, _shared_storage, _terms
from ._design import (Design, _as_float_matrix, _dense_gram, _group_sums, _is_symmetric, design_finite,
                      from_array, quadratic_diagonal)
from ._diagonals import gram_diagonal
from ._fuse import fuse
from ._options import n_threads
from ._groups import GroupStatistics, _by_codes
from ._remote import _RemoteRows

_ALGEBRA = ("xb", "xtx", "xty", "yty", "xtwx", "xtwy", "ytwy", "diag_xtx", "diag_xtwx")
_LOSS = ("value", "gradient", "hessian", "scores", "curvature", "diag_hessian")
_OUTPUTS = _ALGEBRA + ("eta", "diag_xvxt") + _LOSS
_OUTPUT_SET = frozenset(_OUTPUTS)
# one value per row or per column: a row that is not finite does not spoil the others
_DIRECT = {"xb", "eta", "diag_xtx", "diag_xtwx", "diag_xvxt"}


def _vector(v: Any, n: int, what: str) -> np.ndarray:
    """v as n finite doubles."""
    a = np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v)
    if a.dtype.kind not in "biuf" or a.shape != (n,):
        raise ValueError(f"`{what}` must be a numeric vector of length {n}.")
    a = np.ascontiguousarray(a, dtype=np.float64)
    if not _core.all_finite(a):
        raise ValueError(f"`{what}` must be finite.")
    return a


def _in_memory(x: Any) -> Any:
    """A design in memory, or a numeric matrix as a design."""
    x = unwrap(x)
    return x if isinstance(x, (Design, _Algebra)) else from_array(x)

_NOT_FINITE = "These `outputs` need a finite design with rows and columns."


class RowKernel:
    """A loss of each row, bound to a response and weights by :func:`row_kernel`.

    Calling it with one predictor per row returns a dictionary with the weighted sum ``value`` and the vectors
    ``gradient`` and ``hessian`` of its first and second derivatives with respect to the predictors.
    """

    _KINDS = ("gaussian", "logit", "poisson", "huber")

    def __init__(self, kind: str, y: np.ndarray, weights: np.ndarray | None, delta: float):
        self.kind, self.n = kind, len(y)
        self._loss = (self._KINDS.index(kind) + 1, y, weights, delta)

    def __call__(self, eta: Any) -> dict[str, Any]:
        out = _core.row_loss(self._loss, _vector(eta, self.n, "eta"))
        return {k: out[k] for k in ("value", "gradient", "hessian")}

    def __repr__(self) -> str:
        return f"<XtX row kernel: {self.kind}, {self.n} rows>"


def row_kernel(kind: str, y: Any, *, weights: Any = None, delta: float = 1.0) -> RowKernel:
    """Bind a row loss to a response and weights.

    The result gives the derivatives of the loss by row, and :func:`design_products` takes it as `loss` to compute
    the derivatives with respect to the coefficients in one pass over the rows.

    Parameters
    ----------
    kind : {"gaussian", "logit", "poisson", "huber"}
        Half the squared error; the negative log likelihood of a logit or (log link) Poisson model, up to terms
        that do not depend on the predictor; or half the squared error within `delta` and linear tails.
    y
        The response, one finite value per row (a vector, or one column such as ``m.lhs``): in
        [0, 1] for ``"logit"`` (for grouped data, the proportions,
        with the numbers of trials in `weights`), non-negative for ``"poisson"``.
    weights
        Optional non-negative weights. A row of zero weight is skipped.
    delta
        The cutoff of ``"huber"``, a positive number.

    Returns
    -------
    A function of one predictor per row, which returns a dictionary with ``value`` (the weighted sum),
    ``gradient`` and ``hessian`` (one derivative per row).

    Examples
    --------
    >>> import numpy as np, XtX
    >>> K = XtX.row_kernel("logit", [0, 1, 1])
    >>> z = K(np.zeros(3))
    >>> round(z["value"], 4), z["gradient"], z["hessian"]
    (2.0794, array([ 0.5, -0.5, -0.5]), array([0.25, 0.25, 0.25]))
    """
    if kind not in RowKernel._KINDS:
        raise ValueError(f"`kind` must be one of {', '.join(map(repr, RowKernel._KINDS))}.")
    if kind != "huber" and delta != 1:
        raise ValueError("`delta` is the cutoff of the Huber loss.")
    if not (np.isscalar(delta) and np.isfinite(delta) and delta > 0):
        raise ValueError("`delta` must be a positive number.")
    # (copies: the kernel keeps the values it has checked)
    y = np.array(_vector(as_row_scale(y, len(y)), len(y), "y"))
    if kind == "logit" and np.any((y < 0) | (y > 1)):
        raise ValueError("`y` must be in [0, 1] for a logit.")
    if kind == "poisson" and np.any(y < 0):
        raise ValueError("`y` must be non-negative for a Poisson loss.")
    if weights is not None:
        weights = np.array(_vector(weights, len(y), "weights"))
        if np.any(weights < 0):
            raise ValueError("`weights` must be non-negative.")
    return RowKernel(kind, y, weights, float(delta))


@record
def design_products(x: Any, b: Any = None, loss: Callable | None = None, *, y: Any = None, w: Any = None,
                    V: Any = None, offset: Any = None, by: Any = None, outputs: Any) -> dict[str, Any]:
    """Compute the products of a design that `outputs` names.

    One call gives, for instance, the two sides of the equations of a weighted regression, predictions with their
    variances, or a loss with its derivatives. The work that the products share is done once.

    Parameters
    ----------
    x
        A design, a numeric matrix or a remote design.
    b
        The coefficients, one per column: for ``xb``, ``eta`` and the outputs of a loss.
    loss
        A :func:`row_kernel`, or a function ``loss(eta, rows, order)``: see Notes.
    y
        The response, a vector or a matrix with one row per row of `x`.
    w
        Row weights, of any sign, for ``xtwx``, ``xtwy``, ``ytwy`` and ``diag_xtwx`` only. The weights of a loss
        belong to the loss.
    V
        A matrix with one row and one column per coefficient, for ``diag_xvxt``.
    offset
        One value per row, added to ``xb`` in ``eta`` and in the loss.
    by
        One group label per row, for ``scores``.
    outputs : str or list of str
        The products to return. Every input must be used by one of them, and all their inputs must be given.

        * ``xb``: X b. ``eta``: X b + offset.
        * ``xtx``, ``xty``, ``yty``: X'X, X'y, y'y.
        * ``xtwx``, ``xtwy``, ``ytwy``: X'WX, X'Wy, y'Wy, with W = diag(w).
        * ``diag_xtx``, ``diag_xtwx``: the diagonals of X'X and X'WX, one value per column.
        * ``diag_xvxt``: the diagonal of X V X', one value per row: the variances of the predictions when V is the
          covariance of the coefficients.
        * ``value``, ``gradient``, ``hessian``: the loss summed over the rows, and its first and second
          derivatives with respect to `b`.
        * ``diag_hessian``: the diagonal of ``hessian``. ``curvature``: the second derivative of each row's loss
          with respect to its predictor.
        * ``scores``: the gradient by group, a :class:`GroupStatistics` with one row per label of `by`, in order of first
          appearance.

    Returns
    -------
    dict
        One entry per name of `outputs`, in their order. As with ``D.T @ y``, a vector `y` gives vectors ``xty``
        and ``xtwy`` and numbers ``yty`` and ``ytwy``; a matrix gives matrices.

    Notes
    -----
    A function `loss` is called once, with the predictors ``eta`` of all the rows, their positions ``rows`` (a
    slice, for ``y[rows]``) and the highest derivative needed: ``order`` 0 for ``value`` alone, 1 with ``gradient``
    or ``scores``, 2 with ``hessian``, ``diag_hessian`` or ``curvature``. It returns a dictionary with ``value``
    (the sum) and the vectors ``d1`` and ``d2`` of derivatives with respect to ``eta``, those that the request
    needs. If it takes a fourth argument and `V` is given, that argument is the diagonal of X V X'. A loss that is
    not finite raises ``FloatingPointError``, so that an optimizer can shorten its step.

    The design must be finite and have rows, except for ``xb``, ``eta`` and the diagonals, which then have the
    missing values of the dense computation.

    With a remote design, `y`, `w` and `offset` are columns or SQL expressions of the table (strings), or columns
    of the design, and ``xb``, ``eta`` and ``diag_xvxt`` are lazy columns. A loss needs the rows in memory: see
    :func:`design_reduce`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "w": [1.0, 2.0, 1.0, 2.0]})
    >>> D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> z = XtX.design_products(D, y=d.y, w=d.w, outputs=["xtwx", "xtwy"])
    >>> b = np.linalg.solve(z["xtwx"], z["xtwy"])
    >>> b.round(4)
    array([1.2143, 0.4286])
    >>> p = XtX.design_products(D, b, V=np.linalg.inv(z["xtwx"]), outputs=["xb", "diag_xvxt"])
    >>> p["diag_xvxt"].round(4)
    array([0.4524, 0.2381, 0.1667, 0.4524])
    >>> K = XtX.row_kernel("gaussian", d.y, weights=d.w)
    >>> bool(np.allclose(XtX.design_products(D, b, K, outputs="gradient")["gradient"], 0))
    True
    """
    x = unwrap(x)
    names = [outputs] if isinstance(outputs, str) else list(outputs)
    want = set(names)
    if not names or len(want) < len(names) or not want <= _OUTPUT_SET:
        raise ValueError(f"`outputs` must be different names among {', '.join(_OUTPUTS)}.")
    objective = not want.isdisjoint(_LOSS)
    eta = objective or "eta" in want
    if objective and loss is not None and not callable(loss):
        raise TypeError("`loss` must be a row_kernel() or a function.")
    pass_q = objective and V is not None and _takes_quadratic(loss)

    def check(value: Any, name: str, needed: bool) -> None:
        if needed and value is None:
            raise ValueError(f"`outputs` needs `{name}`.")
        if not needed and value is not None:
            raise ValueError(f"`{name}` is not used by `outputs`.")

    check(loss, "loss", objective)
    check(b, "b", eta or "xb" in want)
    check(by, "by", "scores" in want)
    check(y, "y", not want.isdisjoint({"xty", "yty", "xtwy", "ytwy"}))
    check(w, "w", not want.isdisjoint({"xtwx", "xtwy", "ytwy", "diag_xtwx"}))
    check(V, "V", "diag_xvxt" in want or pass_q)
    if not eta:
        check(offset, "offset", False)
    # the diagonal of a matrix that is requested too is read from it
    need = {k for k in want if not (k.startswith("diag_") and k[5:] in want)}

    if isinstance(x, _RemoteRows):
        if objective:
            raise NotImplementedError("A loss needs the rows in memory: evaluate it on batches with design_reduce().")
        out = _remote_products(x, b, y, w, V, offset, need)
    else:
        x = _in_memory(x)
        if b is not None:
            b = _vector(b, x.p, "b")
        # A matrix that the caller can change is read again at each call. For a value or a gradient, X b tells: it is
        # not finite in a row that has such an entry, when no coefficient is zero (see the end of this function).
        shown = isinstance(loss, RowKernel) and want <= {"value", "gradient", "eta"} and (
            isinstance(x, Design) and _shared_storage(x) and x._scale is None and x.n > 0 and bool(np.all(b)))
        # (within the bounds of the structured kernels, a design is finite)
        bounded = shown or not want <= _DIRECT and x.n > 0 and x.p > 0 and _bounded(x)
        if not (bounded or want <= _DIRECT or x.n and x.p and design_finite(x)):
            raise ValueError(_NOT_FINITE)
        if V is not None:
            V = np.asarray(V, dtype=np.float64)
            if V.shape != (x.p, x.p) or not np.all(np.isfinite(V)):
                raise ValueError(f"`V` must be a finite {x.p} x {x.p} matrix.")
        if offset is not None:
            offset = _vector(offset, x.n, "offset")
        if w is not None:
            w = _vector(w, x.n, "w")
        out = _local_products(x, b, y, w, V, offset, need) if not objective else {}
        if objective:
            out.update(_local_products(x, None, y, w, None, None, need - {"xb", "eta", "diag_xvxt"}))
            try:
                out.update(_loss_products(x, b, loss, V, offset, by, need, pass_q, bounded))
            except FloatingPointError:
                if shown and not design_finite(x):
                    raise ValueError(_NOT_FINITE) from None
                raise
    for k in want - need:
        out[k] = np.diagonal(out[k[5:]]).copy()
    return {k: out[k] for k in names}


def _takes_quadratic(loss: Any) -> bool:
    """Does a function `loss` take a fourth argument, for the diagonal of X V X'?"""
    if isinstance(loss, RowKernel):
        return False
    try:
        par = inspect.signature(loss).parameters.values()
    except (TypeError, ValueError):
        return False
    return sum(a.kind in (a.POSITIONAL_ONLY, a.POSITIONAL_OR_KEYWORD) for a in par) >= 4


# ----------------------------------------------------------------------
# In memory
# ----------------------------------------------------------------------


def _local_products(x: Any, b: Any, y: Any, w: Any, V: Any, offset: Any, need: set) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if b is not None and "diag_xvxt" in need:
        out["xb"], out["diag_xvxt"] = _predict(x, b, V)
    elif b is not None:
        out["xb"] = x @ b
    elif "diag_xvxt" in need:
        out["diag_xvxt"] = quadratic_diagonal(x, V)
    if "eta" in need:
        out["eta"] = out["xb"] if offset is None else out["xb"] + offset
    Y, vec = (None, False) if y is None else _as_float_matrix(y, x.n, "y")
    if Y is not None and not _core.all_finite(Y):
        raise ValueError("`y` must be finite.")
    for gram, xy, yy, diag, weights in (("xtx", "xty", "yty", "diag_xtx", None),
                                        ("xtwx", "xtwy", "ytwy", "diag_xtwx", w)):
        if gram in need and xy in need:
            out[gram], out[xy] = _normal_equations(x, Y, weights)
        elif gram in need:
            out[gram] = x.crossprod(weights=weights)
        elif xy in need:
            out[xy] = x.T @ (Y if weights is None else np.asfortranarray(weights[:, None] * Y))
        if yy in need:
            with np.errstate(all="ignore"):
                out[yy] = Y.T @ (Y if weights is None else weights[:, None] * Y)
        if diag in need:
            out[diag] = gram_diagonal(x, weights=weights)
        if vec:
            if xy in out:
                out[xy] = out[xy][:, 0]
            if yy in out:
                out[yy] = float(out[yy][0, 0])
    return out


def _normal_equations(x: Any, Y: np.ndarray, w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """X'WX and X'WY, from one pass over the rows when the structured kernels take the design. Extreme weights and
    scales are multiplied in an order that does not overflow or underflow where the product does not."""
    p = x.p
    if isinstance(x, Design):
        s = x._scale
        if s is not None and x._can_fold_scale(Y, weights=w):
            x = x._unscaled()
            sY = [_core.scale_product(s, z) if w is None else _core.scale_product(s, w, z) for z in Y.T]
            return x.crossprod(weights=_core.scale_product(s, s, w)), x.T @ np.column_stack(sY)
        if s is None and x.structured:
            G = _ops.gram(x, w, Y)
            return G[:p, :p].copy(order="F"), G[:p, p:].copy(order="F")
        if x._structure is None:
            G = np.zeros((p + Y.shape[1],) * 2)
            for i0, i1, X in _ops.dense_chunks(x):
                G += _dense_gram(np.column_stack([X, Y[i0:i1]]), None if w is None else w[i0:i1])
            return G[:p, :p].copy(order="F"), G[:p, p:].copy(order="F")
        if w is not None:
            return x.crossprod(weights=w), np.column_stack([_rows.response(x, w, z) for z in Y.T])
    return x.crossprod(weights=w), x.T @ (Y if w is None else np.asfortranarray(w[:, None] * Y))


def _predict(x: Any, b: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X b and diag(X V X'), which share the look-up of each row's terms."""
    separate = x.n == 0 or x.p == 0 or isinstance(x, Design) and x._structure is None
    if isinstance(x, DesignColumns) or separate:
        return x @ b, quadratic_diagonal(x, V)
    if isinstance(x, Design) and x._scale is not None and x._can_fold_scale(V) and x._can_fold_scale(b):
        xb, q = _predict(x._unscaled(), b, V)
        return x._scale * xb, x._scale**2 * q
    if (isinstance(x, Design) and x._scale is None and x.structured and _core.safe_product(V)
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


def _loss_products(x: Any, b: np.ndarray, loss: Any, V: Any, offset: Any, by: Any, need: set,
                   pass_q: bool, bounded: bool) -> dict[str, Any]:
    order = 2 if need & {"hessian", "diag_hessian", "curvature"} else 1 if need & {"gradient", "scores"} else 0
    kernel = isinstance(loss, RowKernel)
    if kernel and loss.n != x.n:
        raise ValueError(f"The row kernel has {loss.n} rows and the design {x.n}.")
    out: dict[str, Any] = {}
    if kernel and bounded and isinstance(x, Design) and x._scale is None and not need & {"xb", "diag_xvxt"} and (
            need & {"gradient", "hessian"} or "scores" not in need):
        # One pass over blocks of rows for the value, the gradient, the Hessian and the derivatives by row, from which
        # the kernels of design_statistic() and gram_diagonal() then make the scores and the diagonal. Scores without
        # a gradient or Hessian leave nothing to share: no pass. R's design_products() has the same rule
        # (xtx_local_products()).
        out = _core.tiles(x.n, x.p, _terms(x), b, offset, 2 if "hessian" in need else min(order, 1),
                          ("eta" in need) + 2 * ("scores" in need) + 4 * bool(need & {"diag_hessian", "curvature"}),
                          loss._loss, n_threads()) or {}
        if out:
            _finite_loss(out["value"])
            return _reduce_rows(x, out, out.get("d1"), out.get("d2"), by, need - set(out))
    if "diag_xvxt" in need or pass_q:
        out["xb"], out["diag_xvxt"] = _predict(x, b, V)
    else:
        out["xb"] = x @ b
    out["eta"] = out["xb"] if offset is None else out["xb"] + offset
    d1 = d2 = None
    if kernel:
        if not _core.all_finite(out["eta"]):
            raise FloatingPointError("The loss is not finite.")
        z = loss(out["eta"])
        _finite_loss(z["value"])
        out["value"], d1, d2 = z["value"], z["gradient"], z["hessian"]
    else:
        # (a copy: the function can write in it)
        args = (np.array(out["eta"]), slice(0, x.n), order)
        z = loss(*args, np.array(out["diag_xvxt"])) if pass_q else loss(*args)
        if not isinstance(z, Mapping):
            raise TypeError("`loss` must return a dictionary with `value`, `d1` and `d2`.")
        if "value" in need:
            out["value"] = float(_field(z, "value", ()))
        if need & {"gradient", "scores"}:
            d1 = _field(z, "d1", (x.n,))
        if order == 2:
            d2 = _field(z, "d2", (x.n,))
    return _reduce_rows(x, out, d1, d2, by, need)


def _reduce_rows(x: Any, out: dict, d1: Any, d2: Any, by: Any, need: set) -> dict[str, Any]:
    """The outputs that are sums over the rows of the derivatives of their losses."""
    if "gradient" in need:
        out["gradient"] = x.T @ d1
    if "hessian" in need:
        out["hessian"] = x.crossprod(weights=d2)
    if "diag_hessian" in need:
        out["diag_hessian"] = gram_diagonal(x, weights=d2)
    if "curvature" in need:
        out["curvature"] = d2
    if "scores" in need:
        out["scores"] = _scores(x, d1, by)
    return out


def _finite_loss(value: float) -> None:
    if not np.isfinite(value):
        raise FloatingPointError("The loss is not finite.")


def _field(z: Mapping, name: str, shape: tuple) -> np.ndarray:
    if z.get(name) is None:
        raise ValueError(f"`loss` must return `{name}` for these `outputs`.")
    a = np.asarray(z[name], dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"`loss` must return `{name}` as " + ("a number." if shape == () else
                                                                 f"a vector of length {shape[0]}."))
    if not np.all(np.isfinite(a)):
        raise FloatingPointError(f"The loss is not finite (`{name}`).")
    return a


def _scores(x: Any, d1: np.ndarray, by: Any) -> GroupStatistics:
    codes, G, labels = _by_codes(by, x.n, sort=False)  # (in order of first appearance)
    return GroupStatistics(_group_sums(x, codes, G, d1), x.columns, {"by": labels})


# ----------------------------------------------------------------------
# Remote designs
# ----------------------------------------------------------------------


def _remote_products(x: Any, b: Any, y: Any, w: Any, V: Any, offset: Any, need: set) -> dict[str, Any]:
    """The products from the database. The row scale of ``s * D`` affects X twice in a Gram matrix, once in X'Y, and
    never Y'Y."""
    from ._remote_columns import RemoteColumn
    from ._remote_scaled import RemoteScaled

    out: dict[str, Any] = {}
    scaled = isinstance(x, RemoteScaled)
    D = x._base if scaled else x
    if b is not None:
        out["xb"] = x @ _vector(b, x.p, "b")
        if offset is not None:
            if isinstance(offset, str):
                offset = D.column(offset)
            if not isinstance(offset, RemoteColumn) or offset.k != 1:
                raise TypeError("`offset` must be one column or SQL expression of the remote data.")
        out["eta"] = out["xb"] if offset is None else out["xb"] + offset
    if V is not None:
        out["diag_xvxt"] = quadratic_diagonal(x, V)
    ys, vec = [], False
    if y is not None:
        if isinstance(y, RemoteColumn):
            vec, ys = y._vec, [y[:, j] for j in range(y.k)]
        else:
            vec = isinstance(y, str)
            ys = [y] if vec else list(y)
        if not ys:
            raise ValueError("`y` must name at least one column or SQL expression.")

    def direct(gram: str, xy: str, yy: str, diag: str, weights: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if diag in need:
            out[diag] = gram_diagonal(x, weights=weights)
        if not scaled and need & {xy, yy}:
            m = D._moments(ys, weights, gram in need)
            out.update({gram: m["xtx"], xy: m["xty"], yy: m["yty"]})
        else:
            if gram in need:
                out[gram] = x.crossprod(weights=weights)
            if xy in need:
                out[xy] = D._moments(ys, x._times(weights, 1), False)["xty"]
            if yy in need:
                out[yy] = D._moments(ys, weights, False)["yty"]
        if vec:
            if xy in need:
                out[xy] = out[xy][:, 0]
            if yy in need:
                out[yy] = float(out[yy][0, 0])
        return out

    # (one scan for both)
    for part in fuse([lambda: direct("xtx", "xty", "yty", "diag_xtx", None),
                      lambda: direct("xtwx", "xtwy", "ytwy", "diag_xtwx", w)]):
        out.update(part)
    return out
