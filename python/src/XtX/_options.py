"""The options of the package: :func:`options`, R's ``options(xtx.* = )``.

The names are those of the options of the R package without their prefix ``xtx.``, for the options that the
Python package implements (the others are listed in the section Options of R's ``?XtX``).
"""

from __future__ import annotations

import math
from typing import Any

from . import _core

# (None: no value set, the default applies)
_DEFAULTS: dict[str, Any] = {"threads": None, "remote_compress_max": _core.COMPRESS_MAX}
_STATE = dict(_DEFAULTS)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _max_threads() -> int:
    """The available threads: the processors reported by OpenMP or the configured team size, capped by OMP_THREAD_LIMIT; one in a forked process."""
    return _core.max_threads()


def _resolve_threads(n: float) -> int:
    """n (a count, 0 for all, or a fraction in (0, 1)) as a number of threads in 1 .. _max_threads()."""
    if not (_is_number(n) and (0 < n < 1 or (n >= 0 and (isinstance(n, int) or n.is_integer())))):
        raise ValueError("`threads` must be a number of threads (0 for all of them) or a fraction strictly "
                         "between 0 and 1.")
    m = _max_threads()
    return _core.threads(min(n, m), m)


def n_threads() -> int:
    """The number of threads in use (by default, the core's choice)."""
    cur = _STATE["threads"]
    # options() already resolved the count. A fork can still lower the cap.
    limit = _max_threads()
    return _core.threads(math.nan, limit) if cur is None else min(cur, limit)


def _non_negative(x: Any, what: str) -> int | float:
    if not (_is_number(x) and x >= 0):  # (NaN fails the comparison)
        raise ValueError(f"`{what}` must be a non-negative number.")
    return float(x) if isinstance(x, float) else int(x)


# name: the value to store for a value given (not None), or an error
_CHECKS = {
    "threads": _resolve_threads,
    "remote_compress_max": lambda x: _non_negative(x, "remote_compress_max"),
}


def get(name: str) -> Any:
    """The value of an option, for the package's own code."""
    return _STATE[name]


def _current() -> dict[str, Any]:
    out = dict(_STATE)
    out["threads"] = n_threads()
    return out


def options(**kwargs: Any) -> dict[str, Any]:
    """Get or set the options of XtX.

    With no argument, return the current options. With keyword arguments,
    set those options and return their previous values, as ``options()``
    does in R: ``old = XtX.options(threads=1)``, then ``XtX.options(**old)``
    restores what was changed. The names are those of the options of the R
    package without their prefix ``xtx.`` (``options(xtx.threads = 1)`` in
    R), and the defaults are the same.

    Parameters
    ----------
    threads : int or float
        The number of threads of the dense fill and of the kernels: a
        count, 0 for all the available threads, or a fraction strictly
        between 0 and 1 of them (rounded up). The default is half of the
        available threads, rounded up, or fewer in a container with a smaller
        CPU limit (Linux) unless ``OMP_NUM_THREADS`` is set. Availability
        follows the current processor count reported by OpenMP. When
        ``OMP_NUM_THREADS`` is set, XtX uses the larger of that setting and
        OpenMP's configured team size. ``OMP_THREAD_LIMIT`` caps both.
        Without OpenMP or in a forked process, XtX uses one thread.
        ``XtX.options()["threads"]`` is the number in use. Local sums and
        products repeat for the same inputs, representation, build,
        hardware, numerical libraries and thread settings. Changing any
        of these can change rounding.

        Sibling hardware threads can share a core. In a restricted job, set the
        BLAS thread limit separately before starting Python. While several
        threads of XtX split the rows, the BLAS of SciPy's wheels
        (OpenBLAS, or Apple's Accelerate since macOS 15) is kept to one
        thread, then given back its threads. With one thread of XtX, it
        still uses its own threads for the numeric columns in products
        such as ``D.crossprod()`` and in :func:`qr`, which helps
        wide designs. To run
        everything on one thread with OpenBLAS, also set the environment
        variable ``OPENBLAS_NUM_THREADS=1``.
    remote_compress_max : float
        The most distinct rows that ``design_cells()`` and
        ``design_reduce(compress=True)`` may have (default 1e6).

    Returns
    -------
    dict
        With no argument, every option. Otherwise the previous values of
        the options that were set.

    Raises
    ------
    TypeError
        If a name is not an option.
    ValueError
        If a value is invalid. No option is changed then.

    Notes
    -----
    ``None`` restores the default of an option, as
    ``options(xtx.threads = NULL)`` does in R. The options are read when
    an operation runs: a change applies to the designs already built.

    Examples
    --------
    >>> import XtX
    >>> old = XtX.options(threads=1)
    >>> XtX.options()
    {'threads': 1, 'remote_compress_max': 1000000.0}
    >>> XtX.options(**old) == {"threads": 1}
    True
    """
    unknown = [f"'{k}'" for k in kwargs if k not in _CHECKS]
    if unknown:
        raise TypeError("options() got unknown option%s %s; the options are: %s." % (
            "s" if len(unknown) > 1 else "", ", ".join(unknown), ", ".join(_CHECKS)))
    # (every value is checked before any is set)
    new = {k: _DEFAULTS[k] if v is None else _CHECKS[k](v) for k, v in kwargs.items()}
    cur = _current()
    if not kwargs:
        return cur
    _STATE.update(new)
    return {k: cur[k] for k in kwargs}
