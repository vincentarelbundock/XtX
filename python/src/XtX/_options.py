"""The options of the package: :func:`options`, R's ``options(xtx.* = )``.

The names are those of the options of the R package without their prefix ``xtx.``, for the options that the
Python package implements (the others are listed in the section Options of R's ``?XtX``).
"""

from __future__ import annotations

import math
import os
from typing import Any

from . import _core

# (None: no value set, the default applies)
_DEFAULTS: dict[str, Any] = {"threads": None, "remote_compress": "auto", "remote_compress_max": _core.COMPRESS_MAX,
                             "remote_compress_ratio": None}
_STATE = dict(_DEFAULTS)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _max_threads() -> int:
    """The available threads: OpenMP's maximum, capped by OMP_THREAD_LIMIT; one in a forked process."""
    m = _core.max_threads()
    lim = os.environ.get("OMP_THREAD_LIMIT")
    if lim and lim.isdigit() and int(lim) > 0:
        m = min(m, int(lim))
    return max(1, m)


def _resolve_threads(n: float) -> int:
    """n (a count, 0 for all, or a fraction in (0, 1)) as a number of threads in 1 .. _max_threads(), as R's
    xtx_resolve_threads()."""
    if not (_is_number(n) and (0 < n < 1 or (n >= 0 and (isinstance(n, int) or n.is_integer())))):
        raise ValueError("`threads` must be a number of threads (0 for all of them) or a fraction strictly "
                         "between 0 and 1.")
    m = _max_threads()
    if n == 0:
        return m
    if n < 1:
        return max(1, math.ceil(m * n))
    return min(int(n), m)


def n_threads() -> int:
    """The number of threads in use (by default half of those available)."""
    cur = _STATE["threads"]
    return _resolve_threads(0.5 if cur is None else cur)


def compress_mode(mode: Any, what: str = "compress") -> Any:
    """A compression mode as "auto", True or False (R's xtx_compress_mode(); "always" and "never" are
    Python's)."""
    if mode is True or mode is False or mode == "auto":
        return mode
    if mode == "always":
        return True
    if mode == "never":
        return False
    raise ValueError(f'`{what}` must be "auto", True ("always") or False ("never").')


def _non_negative(x: Any, what: str, unset: str = "") -> int | float:
    if not (_is_number(x) and x >= 0):  # (NaN fails the comparison)
        raise ValueError(f"`{what}` must be {unset}a non-negative number.")
    return float(x) if isinstance(x, float) else int(x)


# name: the value to store for a value given (not None), or an error
_CHECKS = {
    "threads": _resolve_threads,
    "remote_compress": lambda x: compress_mode(x, "remote_compress"),
    "remote_compress_max": lambda x: _non_negative(x, "remote_compress_max"),
    "remote_compress_ratio": lambda x: _non_negative(x, "remote_compress_ratio", "None or "),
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
        available threads, rounded up. The available threads are those
        OpenMP reports, capped by the environment variable
        ``OMP_THREAD_LIMIT``; without OpenMP, or in a process forked from
        the one that imported XtX, one. A larger count is capped.
        ``XtX.options()["threads"]`` is the number in use. Results are the
        same for a given number of threads, whatever the machine.

        This is not the number of threads of SciPy's BLAS. While several
        threads of XtX split the rows, the BLAS of SciPy's wheels
        (OpenBLAS, or Apple's Accelerate since macOS 15) is kept to one
        thread, then given back its threads. With one thread of XtX, it
        still uses its own threads for the numeric columns in products
        such as ``D.crossprod()`` and in :func:`qr`, which helps
        wide designs. To run
        everything on one thread with OpenBLAS, also set the environment
        variable ``OPENBLAS_NUM_THREADS=1``.
    remote_compress : {"auto", True, False}
        Whether the products of remote designs are computed from the
        distinct rows of the design: ``"auto"`` (the default), ``True``
        (or ``"always"``), ``False`` (or ``"never"``). See the argument
        `compress` in ``materializer_params``, which sets it for one design (see
        :data:`FormulaicMaterializer`).
    remote_compress_max : float
        The most distinct rows that a compressed product may have (default
        1e6).
    remote_compress_ratio : float or None
        When set, ``"auto"`` compresses only when the distinct rows are
        also at most that fraction of the rows (default None: the rule of
        each operation applies alone).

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
    >>> old = XtX.options(threads=1, remote_compress=False)
    >>> XtX.options()
    {'threads': 1, 'remote_compress': False, 'remote_compress_max': 1000000.0, 'remote_compress_ratio': None}
    >>> XtX.options(**old) == {"threads": 1, "remote_compress": False}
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
