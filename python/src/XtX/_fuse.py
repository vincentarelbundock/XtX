"""Several operations with fewer scans of the database (R: r/R/fuse.R; the plan is that of c/src/fuse.c)."""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from contextvars import copy_context
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from . import _core, _explain
from ._optional import pd
from ._remote_dialects import DialectConnection, driver_error

if TYPE_CHECKING:
    from ._graph import Scope
    from ._remote import RemoteDesign

_DEPTH = 50  # the most functions evaluated inside of each other


class _Cell:
    """A function to evaluate, or a query to send: with its value or its error when it is done."""

    def __init__(self, run: Callable[..., Any] | None = None, design: Any = None, sql: str = ""):
        self.run, self.design, self.sql = run, design, sql
        # A query can resume an outer keyword callback while a nested
        # graph is executing. Keep its grouping and count policy local.
        self.context = copy_context() if run is not None else None
        self.done, self.value, self.error = False, None, None
        self.needs: dict[str, _Cell] = {}  # the functions whose values are the arguments of `run`

    def evaluate(self) -> None:
        assert self.run is not None and self.context is not None
        self.error = next((c.error for c in self.needs.values() if c.error is not None), None)
        if self.error is None:
            try:
                self.value = self.context.run(self.run, **{name: c.value for name, c in self.needs.items()})
            except Exception as e:
                self.error = e
        self.done = True
        for c in [c for c in _state.waiting if all(d.done for d in c.needs.values())]:
            _state.waiting.remove(c)
            assert _state.todo is not None
            _state.todo.insert(0, c)


class _State(threading.local):
    todo: list[_Cell] | None = None  # functions not started; None: nothing is being fused
    waiting: list[_Cell] = []  # functions that need a value that is not there
    pending: list[_Cell] = []  # queries without a result


_state = _State()


@overload
def design_fuse(*, compress: bool = ...) -> Scope: ...
@overload
def design_fuse(*, compress: bool = ..., **expressions: Callable[..., Any]) -> dict[str, Any]: ...
def design_fuse(*, compress: bool = False, **expressions: Callable[..., Any]) -> dict[str, Any]:
    """Compute several operations with fewer scans.

    Use a context manager or give operations as functions by keyword. On a remote design, operations that sum
    over the same rows share queries. The results are those of the operations called one by one.

    Parameters
    ----------
    compress : bool
        Explicitly group repeated DuckDB design rows for the whole context.
        Only polynomial reductions over one design are supported.
        Unsupported row operations raise an error. Default False.
    **expressions
        Functions such as ``xtx=lambda: D.crossprod()``. The arguments of a function are the results of those before
        it with these names: ``b=lambda xtx, xty: np.linalg.solve(xtx, xty)``. An argument with a default value keeps
        it. The functions may use several designs, columns and groupings of the same data.

    Returns
    -------
    dict
        With keywords, the value of each function, in order. If some fail, the error of the first is raised.
        Without arguments, a dictionary that is also a context manager. Request results with
        ``out.output(name=value, ...)`` inside ``with design_fuse() as out:`` and read them from ``out`` afterwards.

    Notes
    -----
    Inside the context, operations on XtX designs, groupings, remote columns and their results build a graph,
    including calls through ordinary helper functions. Rebinding a variable leaves previously recorded
    operations attached to their original operands. Only dependencies of requested outputs run.
    Unused deferred operations can be skipped, including their warnings and errors. Python control flow
    and ordinary helper code run immediately. Keep deferred calls free of side effects. For an effect
    that needs a result at a particular point, first evaluate it with ``out.compute(x)`` and then call
    the helper on the concrete value. Printing, testing truth, converting to an array, and methods or
    attributes such as ``x.std()`` or ``x.dtype`` can also force evaluation.

    In a block, a weighted cross-product may scale rows by the square root
    of the weights, so rounding differences can become visible when large
    terms nearly cancel. For the arithmetic as written, compute that product
    outside the block.

    Use ``out.input(array)`` before the first operation on an ordinary array. Other operations on ordinary
    arrays run as usual. The graph borrows arrays, views, weights and selectors. Pending operations
    read them at execution, so keep them stable until the block finishes. Make a copy before recording
    if a later write through any alias must be invisible. ``out.compute(x)`` caches the requested node,
    which may itself be a view. Mutating its concrete value can affect later consumers of that node.
    Unrequested dependencies may run again on the next call and read the current inputs. If you
    plan to read many individual entries of a matrix G, use ``G = out.compute(G)`` before the loop.
    Use ``out.compute(x).copy()`` for independent edits to an array. A deferred variable belongs to
    its block only and ``isinstance(x, np.ndarray)`` is False. Use separate blocks for iterations that
    update inputs and do not nest contexts.

    For an ordinary C- or Fortran-contiguous float64 matrix A, a response
    vector y and a square float64 matrix V, request just the diagonals::

        with XtX.design_fuse() as out:
            X = out.input(A)
            G = X.T @ X
            out.output(norms=np.diag(G), score=X.T @ y,
                       variances=np.diag(X @ V @ X.T))

    Eligible products avoid both square intermediates. Returning G as well
    uses NumPy multiplication on the original matrix. Unsupported layouts
    or unsafe numerical inputs can require the full intermediates.

    ``out.explain(x)`` returns triples of node number, operation and stage. A negative stage is unused, odd
    stages are independent reductions and even stages contain the intervening algebra. A local block
    can share a Gram and response product or compute a demeaned Gram in bounded blocks.
    Use ``out.explain(x, details=True)`` to preview ready SQL without querying, or
    ``out.explain(x, analyze=True)`` to execute and cache the result and measure returned frames.
    The report contains ``operations``, ``statements``, ``optimizations`` and ``pending`` node numbers.
    Source references and CTEs are textual counts. Host bytes estimate the memory of returned
    data frames, including their indexes. Unavailable measurements are ``None``. Preview covers
    independent reductions on known layouts. Operations needing data or further planning stay pending.

    Use ``out.input(w)`` to make a local weight vector visible to the graph.
    For several responses, keep the column dimension in the multiplication::

        with XtX.design_fuse() as out:
            weights = out.input(w)
            out.output(gram=D.crossprod(weights=weights),
                       rhs=D.T @ (weights[:, None] * Y))

    For a single vector response use ``D.T @ (weights * y)``. Eligible designs can share a traversal. For in-memory diagonals use::

        with XtX.design_fuse() as out:
            out.output(squares=np.diag(D.crossprod(weights=w)),
                       variance=np.diag(D @ V @ D.T))

    With an ordinary array bound by ``A = out.input(X)``, the middle matrix
    can itself be computed in the block, as in ``np.diag(A @ np.linalg.inv(A.T @ A) @ A.T)``.
    An unsupported dtype or shape can still require the full product.

    For a nonsingular upper triangular factor R and a column permutation pivot,
    ``np.sum(np.linalg.solve(R.T, np.asarray(D)[:, pivot].T)**2, axis=0)``
    computes squared row norms without forming an inverse. This dense calculation
    materializes the design and the solution. Check numerical rank first.

    Local weighted products can share a predictor and evaluate row expressions
    in bounded blocks. For example, one logistic regression update uses::

        from scipy.special import expit

        with XtX.design_fuse() as out:
            eta = D @ beta
            mu = expit(eta)
            w = mu * (1 - mu)
            out.output(gram=D.crossprod(weights=w), rhs=D.T @ (w * eta + (y - mu)))

    The same optimization accepts ``D.T @ (w * D)`` and a related scalar sum.
    A gradient such as ``D.T @ (mu - y)`` can also share a pass with the sum
    of a loss without building a Gram matrix. Supported operations on contiguous
    float64 vectors or single columns include ``np.log1p``, ``np.expm1``,
    ``np.sign`` and comparisons such as ``1.0 - 2.0 * (eta < 0)``.
    An ordinary matrix ``X = out.input(A)`` can use ``X.T @ (w[:, None] * X)`` with a deferred
    weight vector. The column axis matters because a bare NumPy vector scales columns. A weighted
    pass can also return requested intermediates such as ``mu``. Look for ``tiled row expressions``
    in the analyzed report to confirm execution.

    Grouped statistics can stay in SQL. Repeated demeaning can share rows through common table expressions.
    One statement can still scan the source more than once. A product can also supply a remote design's
    row count. Inside a context, use ``out.compute(d.n)`` when control flow needs the count immediately.
    If both grouped scores and their Gram matrix are outputs, the Gram matrix can be computed locally
    from the returned scores. Requesting only the Gram matrix keeps the grouped reduction in SQL.

    When every row of D is identical within each group g and D starts with
    an intercept, you can explicitly compress the regression into grouped
    sums. The first column of S gives cell counts. Keep a column axis when
    dividing, so each row is scaled by its own square root of the count::

        with XtX.design_fuse() as out:
            S = g.T @ XtX.column_stack([D, y, y * y])
            A = S[:, :-1] / np.sqrt(S[:, :1])
            out.output(gram=A.T @ A, n=S[:, 0].sum(), yy=S[:, -1].sum())
        out["gram"][-1, -1] = out["yy"]

    The final assignment restores the sum of squared responses because y
    may vary within groups. On a remote design the normalized Gram and
    totals can share one SQL query. A nonpositive or nonfinite denominator
    falls back to array division. XtX does not check that D is constant
    within groups or choose groups for you.

    For unweighted group means M and sample standard deviations S of the same design X,
    ``(X - g @ M) / (g @ S)`` can share one grouped subquery and join. Choose columns with
    positive group standard deviations before dividing. Omit the intercept. A design can also be divided
    by another statistic of each of its columns, as in ``X / (g @ XtX.design_statistic(X, "max", by=g))``.
    A lookup ``g @ M`` stays constant within g through scalar arithmetic, allowing a subsequent
    ``design_statistic(..., "varying", by=g)`` to skip regrouping while checking for missing values.

    A weighted crosstab of two groupings is a SciPy sparse matrix, and its
    products run locally. Use an explicit column axis for the divisor so
    that division scales rows::

        with XtX.design_fuse() as out:
            N = g.T @ (w * h)
            d = g.T @ w
            b = g.T @ (w * X)
            out.output(S=N.T @ (N / d[:, None]), B=N.T @ (b / d[:, None]))

    Group weight totals must be finite and nonzero.

    With keyword arguments, each function runs until it first needs a sum from the database. When all of them have, the sums are computed
    together:

    - only operations on the same rows (the same table and the same filter, which leaves out the rows with missing
      values of a design) can share a query;
    - a sum that several operations of a query need, such as the number of rows or an entry of X'X, is computed once;
    - sums by the factors of the designs share a query if there are at most 10,000 combinations of their levels. With
      more, those by the same factors share one, and the others are separate, since one query would compute sums that
      no operation reads: X'X of a design with several factors needs their pairs, and X'y each factor;
    - sums by a grouping (``by``) share a query with other sums by the same grouping and the same factors. The others
      are separate queries.

    A function that needs the result of another waits for it, and the sums that are ready at the same time are computed
    together. A step inside of a function is not seen: ``((y - y.mean()) ** 2).sum()`` needs two queries and runs the
    second alone. Write ``m=lambda: y.mean(), tss=lambda m: ((y - m) ** 2).sum()`` to share both. Operations that write
    a temporary table do so alone. With data in memory, the operations are computed one after the other.

    Examples
    --------
    >>> import duckdb, numpy as np, XtX
    >>> from formulaic import model_matrix
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1, 2), (2, 3), (3, 7)) t(x, y)")
    >>> D = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
    >>> y = D.column("y")
    >>> def coefficients(D, y):
    ...     return np.linalg.solve(D.T @ D, D.T @ y)
    >>> with XtX.design_fuse() as out:
    ...     b = coefficients(D, y)
    ...     out.output(beta=b, rss=((y - D @ b) ** 2).sum())
    >>> out["beta"].round(4)
    array([-1. ,  2.5])
    >>> z = XtX.design_fuse(  # two queries
    ...     xtx=lambda: D.crossprod(),
    ...     xty=lambda: D.T @ y,
    ...     b=lambda xtx, xty: np.linalg.solve(xtx, xty),
    ...     rss=lambda b: ((y - D @ b) ** 2).sum(),
    ... )
    >>> z["b"].round(4), round(float(z["rss"]), 4)
    (array([-1. ,  2.5]), 1.5)
    """
    if type(compress) is not bool:
        raise TypeError("compress must be a boolean")
    if compress and expressions:
        raise ValueError("Use a with block for compressed design_fuse().")
    if not expressions:
        from ._graph import Scope

        return Scope(compress)
    for name, f in expressions.items():
        if not callable(f):
            raise TypeError(f"`{name}` must be a function, such as `{name}=lambda: D.crossprod()`.")
    names = list(expressions)
    needs = [_arguments(name, f, names[:i]) for i, (name, f) in enumerate(expressions.items())]
    return dict(zip(names, fuse(list(expressions.values()), [{a: names.index(a) for a in n} for n in needs])))


def _arguments(name: str, f: Callable[..., Any], before: list[str]) -> list[str]:
    """The arguments that a function needs: results of the functions before it."""
    try:
        parameters = inspect.signature(f).parameters.values()
    except (TypeError, ValueError):  # (a function in C may not say)
        return []
    out = [p.name for p in parameters
           if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    for a in out:
        if a not in before:
            raise TypeError(f"`{name}` needs `{a}`, which is not the name of a function before it.")
    return out


def fuse(functions: list[Callable[..., Any]], needs: list[dict[str, int]] | None = None) -> list[Any]:
    """The values of functions, their queries fused. `needs`: for each, its arguments and the numbers of the functions
    before it whose values they are. Within another fuse(), they join its functions.

    RemoteDesign._query() is the one place where a sum is asked of the database. While functions are being fused, a
    query that can share a statement is not sent: it is `pending`, and the next function is evaluated there, inside
    of the call, until none is left. The innermost call then sends all that is pending as few statements, and the
    functions go on, the last first. A function that needs the values of others is `waiting` until they are there."""
    outer = _state.todo is None
    if outer and len(functions) < 2:
        return [f() for f in functions]
    cells = [_Cell(f) for f in functions]
    for c, need in zip(cells, needs or []):
        c.needs = {name: cells[i] for name, i in need.items()}
    if outer:
        _state.todo, _state.waiting, _state.pending = [], [], []
    assert _state.todo is not None
    _state.todo[:0] = [c for c in cells if not c.needs]
    _state.waiting += [c for c in cells if c.needs]
    try:
        while not all(c.done for c in cells):
            _state.todo.pop(0).evaluate()
    finally:
        if outer:
            _state.todo, _state.waiting, _state.pending = None, [], []
    return _values(cells)


def _values(cells: list[_Cell]) -> list[Any]:
    for c in cells:
        if c.error is not None:
            raise c.error
    return [c.value for c in cells]


def queries(D: RemoteDesign, sql: list[str], base: str | None = None) -> list[pd.DataFrame]:
    """The results of statements that do not depend on each other."""
    if _explain.previewing.get():
        raise _explain.Captured(D, sql)
    if _state.todo is None:
        return [D._query_now(q) for q in sql]
    cells = [_Cell(design=D, sql=q) for q in sql]
    share = [_core.sql_fusible(q) for q in sql] if base is None else [_core.sql_fusible(base, True)] * len(sql)
    _state.pending += [c for c, s in zip(cells, share) if s]
    for c, s in zip(cells, share):
        if not s:
            c.value, c.done = D._query_now(c.sql), True
    while not all(c.done for c in cells):
        if _state.todo and len(_state.pending) < _DEPTH:
            _state.todo.pop(0).evaluate()
        else:
            _flush()
    return _values(cells)


def _flush() -> None:
    """Send the pending queries, by connection."""
    cells, _state.pending = _state.pending, []
    if not cells:
        raise RuntimeError("Fusion is waiting for a query that is no longer pending.")
    try:
        for group in _by_connection(cells):
            _send(group)
    except Exception as e:
        # Planning and splitting can fail too. Resume every suspended caller.
        for c in cells:
            if not c.done:
                c.error, c.done = e, True


def _by_connection(cells):
    groups: dict[Any, list[_Cell]] = {}
    for c in cells:
        con = c.design._con
        groups.setdefault(con.same() if isinstance(con, DialectConnection) else id(con), []).append(c)
    return groups.values()


def _shared(cells: list[_Cell]):
    if len(cells) > 1:
        # Estimating a merge must never trigger level discovery.
        levels = [[] if c.design._pending_levels else [len(v.levels) for v in c.design._vars] for c in cells]
        sql, parts = _core.sql_fuse([c.sql for c in cells], levels, cells[0].design._dialect)
        for k, statement in enumerate(sql):
            if statement is None:
                continue
            own = [(c, p) for c, p in zip(cells, parts) if p is not None and p[0] == k]
            yield statement, own


def _stopped(e: BaseException) -> bool:
    """Was a query stopped (Ctrl+C, an interrupt, a timeout), or its connection lost? It must not be sent again."""
    e = driver_error(e)
    seen = type(e).__name__
    if not type(e).__module__.endswith("duckdb"):  # (its types are enough, and its messages quote names and values)
        seen += f" {e}"
    return any(w in seen.lower() for w in ("interrupt", "cancel", "timeout", "timed out", "connection", "shutdown"))


def _send(cells: list[_Cell]) -> None:
    first: Exception | None = None  # the error of the first shared statement that fails
    for statement, own in _shared(cells):
        try:
            res = own[0][0].design._query_now(statement)
        except Exception as e:  # (each runs alone and reports its own error, unless the query was stopped)
            first = first or e
            if _stopped(e):
                for c, _ in own:
                    c.error, c.done = e, True
            continue
        if len(own) > 1:
            _explain.fused()
        for c, p in own:
            c.value, c.done = _part(res, *p[1:]), True
    for c in cells:
        if not c.done:
            try:
                c.value = c.design._query_now(c.sql)
            except Exception as e:  # (an error ends a transaction, and those after it only say so)
                c.error = first if first and "transaction is aborted" in str(e) else e
            c.done = True


def _part(res: pd.DataFrame, folds: bool, columns: list[tuple[str, int, int, int]],
          sets: list[tuple[int, list[bool]]]) -> pd.DataFrame:
    """The rows and columns of one query from those of the shared statement: `columns` are (name, column, kind, the
    column that is 1 where a sum is NULL or -1), kind 0 a key, 1 a sum, 2 a sum that is 0 without rows, and 4 the
    number of the grouping set; `sets` are these numbers and the keys of each set."""
    if not folds:
        out = res.iloc[:, [c for _, c, _, _ in columns]].copy()
    elif not sets:
        out = _fold(res, columns, [kind == 0 for _, _, kind, _ in columns])
    else:
        out = pd.concat([_fold(res, columns, by, mask) for mask, by in sets], ignore_index=True)
    out.columns = [name for name, *_ in columns]
    return out


def _fold(res: pd.DataFrame, columns: list[tuple[str, int, int, int]], by: list[bool], mask: int = 0) -> pd.DataFrame:
    """The sums of the rows of `res` with the same values of the columns `by`."""
    code, m = np.zeros(len(res), dtype=np.int64), 1
    for (_, c, _, _), key in zip(columns, by):
        if key:
            k, u = pd.factorize(res.iloc[:, c], use_na_sentinel=False)
            code, u = pd.factorize(code * max(len(u), 1) + k)
            m = len(u)
    first = np.zeros(m, dtype=np.int64)
    first[code[::-1]] = np.arange(len(res))[::-1]
    data: list[Any] = []
    for (_, c, kind, null), key in zip(columns, by):
        if kind == 4:
            data.append(pd.Series(np.full(m, mask)))
        elif kind == 0:
            data.append(res.iloc[first, c].reset_index(drop=True) if key else pd.Series([None] * m, dtype=object))
        else:
            v = pd.to_numeric(res.iloc[:, c]).to_numpy(dtype=np.float64, na_value=np.nan)
            some = res.iloc[:, null].to_numpy() != 1 if kind != 2 else np.ones(len(v), dtype=bool)
            if kind > 4:  # the smallest, the largest (NaN is the largest)
                s = np.full(m, np.nan if kind == 5 else -np.inf)
                with np.errstate(invalid="ignore"):
                    (np.fmin if kind == 5 else np.maximum).at(s, code[some], v[some])
                s[np.bincount(code[some], minlength=m) == 0] = np.nan
                data.append(pd.Series(s))
                continue
            s = np.bincount(code[some], weights=v[some], minlength=m).astype(np.float64)  # (integers without rows)
            if kind == 1:
                s[np.bincount(code[some], minlength=m) == 0] = np.nan
            data.append(pd.Series(s))
    return pd.DataFrame(dict(enumerate(data)), index=range(m))
