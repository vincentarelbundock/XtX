"""Ordinary-range comparisons, as in within_roundoff in R's helpers.R."""

import numpy as np


def assert_within_roundoff(got, expected, absolute, terms):
    """Compare two sums using the estimated sum of absolute contributions.

    Each side costs gamma(k) times that sum, k = terms + 4 for products
    and division. Accounting for the rounding of the estimate gives
    2 gamma(k)/(1 - gamma(k)) = 2 ku/(1 - 2 ku). Check difficult
    cancellation, underflow and overflow separately with known answers.
    """
    got, expected, absolute = map(np.asarray, (got, expected, absolute))
    assert got.shape == expected.shape == absolute.shape
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(got[~finite], expected[~finite])
    assert np.isfinite(absolute[finite]).all() and (absolute[finite] >= 0).all()
    terms = np.asarray(terms, dtype=float)
    t = (terms + 4) * (np.finfo(float).eps / 2)
    assert np.all((terms >= 0) & (t < .5))
    factor = np.broadcast_to(2 * t / (1 - 2 * t), expected.shape)
    bound = factor[finite] * absolute[finite]
    error = abs(got[finite] - expected[finite])
    failed = ~(error <= bound)
    assert not failed.any(), (error[failed], bound[failed])
