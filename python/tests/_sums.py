"""Exact sums of products and the error bounds of notes/architecture/ARITHMETIC.md."""

from fractions import Fraction

import numpy as np

U = Fraction(1, 2**53)
# Roundings of each term, by class of operands. EXACT: one operand, or level by level. LEVEL: level or group by numeric.
EXACT, LEVEL, NUMERIC = 0, 2, 520


def _round(x):
    try:
        return float(x)
    except OverflowError:
        return np.inf if x > 0 else -np.inf


def _underflow(x, inexact=False):
    """Half the smallest subnormal, if x is subnormal and inexact."""
    return Fraction(1, 2**1075) if 0 < abs(x) < Fraction(1, 2**1022) and (inexact or float(x) != x) else 0


def _term(a, w, b):
    """The exact product (a w) b, and the most that underflow takes from it in this order."""
    first = _underflow(a * w) * abs(b)
    return a * w * b, first + _underflow(a * w * b, first > 0)


def _check(got, terms, c, second=0):
    """One cell. terms holds (exact product, underflow, count)."""
    exact = sum(t * k for t, _, k in terms)
    mass = sum(abs(t) * k for t, _, k in terms)
    want = _round(exact)
    if not terms or np.isinf(want):
        assert got == want
        return
    assert np.isfinite(got), (got, want)
    bound = U * abs(exact) + c * U * mass + second + sum(loss * k for _, loss, k in terms) + _underflow(exact)
    error = abs(Fraction(float(got)) - exact)
    assert error <= bound, (got, want, float(error), float(bound))


def _cell(a, w, b):
    """The distinct terms a w b. The middle factor can multiply either of the others first."""
    rows = np.column_stack((a, w, b))
    assert np.isfinite(rows).all()
    rows, counts = np.unique(rows[(rows != 0).all(axis=1)], axis=0, return_counts=True)
    terms = []
    for row, count in zip(rows.tolist(), counts.tolist()):
        x, y, z = map(Fraction, row)
        t, loss = _term(x, y, z)
        terms.append((t, max(loss, _term(z, y, x)[1]), count))
    return terms


def _check_pass(got, cells, c, n):
    """Cells of one pass share the second-order error, which is relative to their largest term."""
    got, c = np.asarray(got), np.broadcast_to(c, np.shape(got))
    assert got.size == len(cells)
    largest = max((abs(t) for cell in cells for t, _, _ in cell), default=0)
    for value, cell, k in zip(got.ravel(), cells, c.ravel()):
        _check(value, cell, int(k), 16 * n**3 * U**2 * largest)


def assert_sums(got, A, B, w=None, *, c=NUMERIC):
    """A' diag(w) B within its bound. c is the class of the cells, or an array of classes."""
    A, B = (np.asarray(x, dtype=float).reshape(len(x), -1) for x in (A, B))
    w = np.ones(len(A)) if w is None else np.asarray(w, dtype=float)
    _check_pass(got, [_cell(a, w, b) for a in A.T for b in B.T], c, len(A))


def assert_diagonal(got, A, w, *, c=NUMERIC):
    """The diagonal of A' diag(w) A within its bound."""
    A = np.asarray(A, dtype=float)
    _check_pass(got, [_cell(a, np.asarray(w, dtype=float), a) for a in A.T], c, len(A))


def assert_rows(got, A, B):
    """Predictions A B within the bound of a projection."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    assert np.shape(got) == A.shape[:1] + B.shape[1:]
    for row, values in zip(A, np.reshape(got, (len(A), -1))):
        for value, b in zip(values, B.reshape(len(B), -1).T):
            _check(value, _cell(row, np.ones(len(b)), b), len(b))


def assert_quadratic(got, A, V):
    """diag(A V A') within its bound: a projection, then a dot product."""
    A, V = np.asarray(A, dtype=float), np.asarray(V, dtype=float)
    assert np.shape(got) == A.shape[:1]
    i, j = np.nonzero(V)
    for value, row in zip(got, A):
        _check(value, _cell(row[i], V[i, j], row[j]), 2 * len(row))
