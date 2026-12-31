"""What designs share with numpy arrays: attributes, the operator methods of
SciPy's iterative solvers, and numpy functions that have a structured product.

A design is a matrix for linear algebra, not an array: elementwise functions
need ``np.asarray(D)``.
"""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from typing import Any

import numpy as np


def unwrap(x: Any) -> Any:
    """The design in formulaic's ``ModelMatrix`` (a proxy), or `x`."""
    return getattr(x, "__wrapped__", x) if hasattr(type(x), "model_spec") else x


def floats(x: Any, what: str = "The operand") -> np.ndarray:
    """An operand in float64, with NaN for a masked value. What is not a real number is refused: NumPy would drop
    imaginary parts, read numbers in text and count the days of dates."""
    from ._remote_columns import RemoteColumn

    if isinstance(x, RemoteColumn):
        raise TypeError(f"{what} is a column of a database, and remote rows have no order to match rows in memory with: "
                        "use a design of the same table, or `to_frame(keep=)` with a key.")
    if isinstance(x, str):
        raise ValueError(f"{what} must hold real numbers, not the string {x!r}. `D.column({x!r})` gives a variable of the "
                         "data of a design.")
    a = x.to_numpy() if hasattr(x, "to_numpy") else x
    mask, a = np.ma.getmask(a), np.asarray(a)
    if a.dtype.kind == "O" and a.ndim:  # (text, decimals and missing values of data frames)
        bad = next((type(v).__name__ for v in a.flat if not isinstance(v, (Real, Decimal, np.bool_, type(None)))), None)
    else:
        bad = None if a.dtype.kind in "biuf" else a.dtype if a.ndim else type(a.item()).__name__
    if bad is not None:
        raise ValueError(f"{what} must hold real numbers, not {bad}.")
    a = np.asarray(a, dtype=np.float64)
    return a if mask is np.ma.nomask else np.where(mask, np.nan, a)


def length_error(must: str, n: int, v: np.ndarray, name: str = '`D.column("name")`') -> ValueError:
    """The error of an array `v` that does not go with the `n` rows of a design: what it must be, what it is, and what
    to do when the design has fewer rows than the data."""
    got = {0: "a single number", 1: v.size}.get(v.ndim, f"an array of shape {v.shape}")
    return ValueError(f"{must} per row of the design: {n}, not {got}. If rows with missing values were dropped, {name} reads "
                      "a variable of the data on the rows that remain.")


def as_row_scale(s: Any, n: int, what: str = "The scale") -> np.ndarray:
    """`s` in float64, with one value per row given as a column (n x 1) made a vector."""
    a = floats(s, what)
    return a[:, 0] if a.ndim == 2 and a.shape == (n, 1) else a


def _dense(x: Any) -> Any:
    """x with its designs replaced by their dense matrices, inside lists, tuples and dicts too."""
    if isinstance(x, MatrixProtocol):
        return np.asarray(x)
    if type(x) in (list, tuple):
        return type(x)(map(_dense, x))
    if type(x) is dict:
        return {k: _dense(v) for k, v in x.items()}
    return x


def _is_operand(x: Any) -> bool:
    """Can x enter a structured product? (Real, with one or two dimensions: np.dot() is then the matrix product.)"""
    if isinstance(x, MatrixProtocol):
        return True
    a = np.asarray(x)
    return a.ndim in (1, 2) and a.dtype.kind in "biuf"


def _dot(a: Any, b: Any, out: Any = None) -> Any:
    if out is None and _is_operand(a) and _is_operand(b):
        return a @ b
    return NotImplemented


def _reduction(name: str):
    def reduce(a: Any, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: Any = False,
               **kwargs: Any) -> Any:
        if (not isinstance(a, MatrixProtocol) or dtype is not None or out is not None or kwargs or 0 in a.shape
                or not (axis is None or type(axis) is int and -2 <= axis < 2)):
            return NotImplemented
        if axis is None:
            value = getattr(np, name)(getattr(a, name)(axis=0))
            return np.full((1, 1), value) if keepdims else value
        value = getattr(a, name)(axis=axis)
        return np.expand_dims(value, axis) if keepdims else value

    return reduce


# Each returns NotImplemented for arguments that need the dense matrix.
_FUNCTIONS = {
    np.dot: _dot,
    np.sum: _reduction("sum"),
    np.mean: _reduction("mean"),
    np.shape: lambda a: a.shape,
    np.ndim: lambda a: a.ndim,
    np.size: lambda a, axis=None: a.size if axis is None else NotImplemented,
}


class MatrixProtocol:
    """The common numpy interface of designs, their combinations and column subsets, and their transposes."""

    ndim = 2
    dtype = np.dtype(np.float64)
    # The operators of NumPy's arrays (`x * D`) and of pandas' objects give way to those of designs.
    __array_priority__ = 100
    __pandas_priority__ = 5000

    @property
    def size(self) -> int:
        """The number of entries of the matrix."""
        return self.shape[0] * self.shape[1]

    def dot(self, other: Any) -> np.ndarray:
        """``x.dot(b)`` is ``x @ b``."""
        return self @ other

    def __rmatmul__(self, A: Any) -> np.ndarray:
        """``A @ x``, which is ``(x.T @ A.T).T``."""
        a = floats(A)
        if a.ndim not in (1, 2) or a.shape[-1] != self.shape[0]:
            raise ValueError(f"matmul: the operand has shape {a.shape}, and the design {self.shape}.")
        try:
            return self.T @ a if a.ndim == 1 else (self.T @ a.T).T
        except MemoryError as exc:
            if isinstance(self, TransposedMatrix):
                raise MemoryError("For the diagonal use ((X @ V) * X).sum(axis=1).") from exc
            raise

    def matvec(self, v: Any) -> np.ndarray:
        """``x @ v``, under the name of SciPy's linear operators (``scipy.sparse.linalg.aslinearoperator(x)``)."""
        return self @ v

    def rmatvec(self, v: Any) -> np.ndarray:
        """``x.T @ v``, under the name of SciPy's linear operators."""
        return self.T @ v

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        """``np.dot()``, ``np.sum()`` and ``np.mean()`` use the structured products; every other numpy function
        gets the dense matrix."""
        if func is np.column_stack:
            from ._remote_columns import column_stack
            return column_stack(*args, **kwargs)
        fast = _FUNCTIONS.get(func)
        if fast is not None:
            out = fast(*args, **kwargs)
            if out is not NotImplemented:
                return out
        return func(*_dense(tuple(args)), **_dense(dict(kwargs)))

    def __pow__(self, k):
        from ._entrywise import power
        return power(self, k)

    def __abs__(self):
        from ._entrywise import transform
        return transform(self, np.abs)

    def __gt__(self, other):
        return np.asarray(self) > other

    def __lt__(self, other):
        return np.asarray(self) < other

    def __ge__(self, other):
        return np.asarray(self) >= other

    def __le__(self, other):
        return np.asarray(self) <= other

    # Python's default would compare identities and give one False for the whole matrix.
    def __eq__(self, other: Any) -> Any:
        raise TypeError("Designs are not compared entry by entry: use `np.asarray(D) == ...`, or `D1 is D2`.")

    def __ne__(self, other: Any) -> Any:
        raise TypeError("Designs are not compared entry by entry: use `np.asarray(D) != ...`, or `D1 is not D2`.")

    __hash__ = object.__hash__


class TransposedMatrix(MatrixProtocol):
    """What the transposes of designs share: ``self.design`` is the design."""

    design: Any

    @property
    def shape(self) -> tuple[int, int]:
        return (self.design.p, self.design.n)

    @property
    def T(self) -> Any:
        return self.design

    def __len__(self) -> int:
        return self.design.p

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return self.design.__array__(dtype=dtype, copy=copy).T

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (p x n, float64)."""
        return self.design.to_numpy().T

    def __getitem__(self, key: Any) -> Any:
        """``D.T[j, i]`` is ``D[i, j].T``: columns of the design, by position or name, then its rows. As for a
        design, the result has two dimensions."""
        if not isinstance(key, tuple):
            key = (key, slice(None))
        if len(key) != 2:
            raise TypeError("A design has two dimensions: select with `D.T[j]`, `D.T[:, i]` or `D.T[j, i]`.")
        j, i = (slice(None) if k is Ellipsis else k for k in key)
        return self.design[i, j].T

    def _scale(self, s: Any) -> np.ndarray:
        """One value per row of the design, i.e. per column of its transpose (as numpy broadcasts)."""
        a, n = floats(s, "The scale"), self.design.n
        if a.ndim == 0 or a.shape == (n,):
            return a
        if a.shape == (1, n):
            return a[0]
        raise ValueError(f"The transpose of a design can only be scaled by a number or a numeric vector of length {n} "
                         "(one value per column).")

    def __mul__(self, s: Any) -> Any:
        """``D.T * s`` (and ``s * D.T``) is ``(s * D).T``: s a number or one value per column."""
        return (self.design * self._scale(s)).T

    __rmul__ = __mul__

    def __truediv__(self, s: Any) -> Any:
        return (self.design / self._scale(s)).T

    def __neg__(self) -> Any:
        return (-self.design).T

    def __pos__(self) -> Any:
        return self

    def sum(self, axis: int = 0) -> np.ndarray:
        """Column sums (axis=0) or row sums (axis=1) of the transpose."""
        return self.design.sum(axis=_other_axis(axis))

    def mean(self, axis: int = 0) -> np.ndarray:
        """Column means (axis=0) or row means (axis=1) of the transpose."""
        return self.design.mean(axis=_other_axis(axis))


def _other_axis(axis: Any) -> Any:
    from ._design import _reduction_axis

    return 1 - _reduction_axis(axis, None)
