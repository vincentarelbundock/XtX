"""The design_fuse context manager and ordered named calculations."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, overload

if TYPE_CHECKING:
    from ._graph import Scope


@overload
def design_fuse(*, compress: bool = ...) -> Scope: ...
@overload
def design_fuse(*, compress: bool = ..., **expressions: Callable[..., Any]) -> dict[str, Any]: ...
def design_fuse(*, compress: bool = False, **expressions: Callable[..., Any]) -> dict[str, Any]:
    """Compute requested outputs of a block or evaluate named functions in order.

    The context manager records a graph of operations. The keyword form
    calls each function directly with its dependencies.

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
    including calls through ordinary helper functions. Only dependencies of requested outputs run.
    Use ``out.input(array)`` to include an ordinary array before its first operation. Other operations on
    ordinary arrays run as usual. Keep the inputs unchanged until the block finishes. Use ``out.compute(x)``
    to evaluate and cache a value for control flow or a function that requires concrete values. Printing,
    converting to an array, and methods and attributes of an array such as ``x.std()`` or ``x.dtype`` also
    evaluate a result. Only questions about its type have another answer than outside of a block:
    ``isinstance(x, np.ndarray)`` is False. A deferred variable belongs to its block only.
    Use a separate block per iteration and do not nest contexts.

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

    For a single vector response use ``D.T @ (weights * y)``.

    Local weighted products can share a predictor and evaluate row expressions
    in bounded blocks. For example, one logistic regression update uses::

        from scipy.special import expit

        with XtX.design_fuse() as out:
            eta = D @ beta
            mu = expit(eta)
            w = mu * (1 - mu)
            out.output(gram=D.crossprod(weights=w), rhs=D.T @ (w * eta + (y - mu)))

    The same optimization accepts ``D.T @ (w[:, None] * D)`` and a related scalar sum.
    A gradient such as ``D.T @ (mu - y)`` can also share a pass with the sum
    of a loss without building a Gram matrix. Supported operations on contiguous
    float64 vectors or single columns include ``np.log1p``, ``np.expm1``,
    ``np.sign`` and comparisons such as ``1.0 - 2.0 * (eta < 0)``.
    Asking for an intermediate such as ``mu``
    also returns its full array and uses ordinary evaluation. Look for
    ``tiled row expressions`` in the analyzed report to confirm execution.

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

    See Also
    --------
    gram_diagonal : weighted sums of squared columns.
    quadratic_diagonal : quadratic forms of rows, including prediction variances.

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
    >>> z = XtX.design_fuse(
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
    needs: dict[str, list[str]] = {}
    for name, f in expressions.items():
        if not callable(f):
            raise TypeError(f"`{name}` must be a function, such as `{name}=lambda: D.crossprod()`.")
        needs[name] = _arguments(name, f, needs)
    values: dict[str, Any] = {}
    for name, f in expressions.items():
        values[name] = f(**{arg: values[arg] for arg in needs[name]})
    return values


def _arguments(name: str, f: Callable[..., Any], before: dict[str, list[str]]) -> list[str]:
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
