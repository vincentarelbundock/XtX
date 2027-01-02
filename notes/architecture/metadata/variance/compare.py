"""Section C experiment. Run with a built XtX on PYTHONPATH. See README.md."""
import math
import os
import sys
from fractions import Fraction as F

THREADS = int(os.getenv("XTX_THREADS", "1"))
if THREADS not in (1, 4) or not __debug__:
    raise ValueError("Use 1 or 4 threads and do not disable assertions.")
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = str(THREADS)

import numpy as np
import XtX
from XtX import _core

XtX.options(threads=THREADS)
STATS = ("var", "sd")
BLOCK, INTERVAL = 2048, 128  # c/include/xtx_core.h, xtx_sums_init in c/src/rows.c
TOL = F(4, 10**16)          # test_stat_kernel.R and test_statistics.py


def rounded(v):
    """Round the nonnegative rational variance and its root independently."""
    if not v:
        return 0., 0.
    try:
        var = float(v)
    except OverflowError:
        var = math.inf
    # Find the binary exponent of the exact variance and the unit of the
    # last place of its root. Compare to the exact squared midpoint.
    a, b = v.numerator, v.denominator
    e = a.bit_length() - b.bit_length()
    if (a << max(-e, 0)) < (b << max(e, 0)):
        e -= 1
    k = max(-1074, e // 2 - 52)
    a, b = a << max(-2*k, 0), b << max(2*k, 0)
    r = math.isqrt(a // b)
    diff = 4*a - b*(2*r + 1)**2
    if diff > 0 or (diff == 0 and r % 2):
        r += 1
    try:
        return var, math.ldexp(r, k)
    except OverflowError:
        return var, math.inf


def oracle(X, g, G, w):
    """Unshifted integer moments on the exact common denominator. No row replication."""
    out = np.full((G, X.shape[1], 2), np.nan)
    for group in range(G):
        rows = np.flatnonzero(g == group + 1)
        freq = [1] * len(rows) if w is None else list(map(int, w[rows]))
        n = sum(freq)
        if n < 2:
            continue
        for j, col in enumerate(X[rows].T):
            values = [(int(f), float(x)) for f, x in zip(freq, col) if f]
            if not all(math.isfinite(x) for _, x in values):
                continue
            ratios = [(f, *x.as_integer_ratio()) for f, x in values]
            scale = max(b for _, _, b in ratios)
            s = q = 0
            for f, a, b in ratios:
                z = a * (scale // b)
                s += f * z
                q += f * z * z
            out[group, j] = rounded(F(n*q - s*s, n*(n-1)*scale*scale))
    return out


def current(X, g, G, w, block):
    """Call the actual production kernel, including every requested retry."""
    def reduce(stat):
        state = _core.stat_new(stat, G, X.shape[1], THREADS)
        result = None
        while result is None:
            for i in range(0, len(X), block):
                b = slice(i, i + block)
                _core.stat_add(state, len(X[b]), g[b], X[b], None if w is None else w[b])
            result = _core.stat_next(state)
        return result
    return np.stack([reduce(stat) for stat in STATS], axis=-1)


class Cell:
    """One shifted pair of sums and the evidence for its research-only bound."""
    def __init__(self):
        self.anchor = None
        self.s = self.q = self.total_s = self.total_q = 0.
        self.unknown = False
        self.safe = self.unit = self.integral = True
        self.peak = self.terms = 0

    def add(self, x, f):
        if not math.isfinite(x):
            self.unknown = True
            return
        if self.anchor is None:
            self.anchor = x
        if x == self.anchor:
            return
        d = x - self.anchor
        t = float(f) * d
        square = t * d
        self.s += t
        self.q += square
        self.terms += 1
        self.unit &= f == 1
        self.safe &= all(math.isfinite(a) and abs(a) >= sys.float_info.min for a in (d, t, square))
        self.integral &= x.is_integer() and self.anchor.is_integer()
        if self.integral:
            self.peak = max(self.peak, abs(int(x) - int(self.anchor)))

    def merge(self):
        self.total_s += self.s
        self.total_q += self.q
        self.s = self.q = 0.

    def finish(self, n, every, strips):
        # Reason 0 accepts, 1 retries range or sign, 2 retries precision.
        if n < 2 or self.unknown:
            return (math.nan, math.nan), 0
        if not self.terms:
            return (0., 0.), 0
        s, q = self.total_s + self.s, self.total_q + self.q
        var = (q - s*s/n) / (n-1)
        raw = var, math.sqrt(var) if var >= 0 else math.nan
        if not self.safe or n > 2**53 or not math.isfinite(var) or var <= 0:
            return raw, 1

        # The error enclosure uses only moments and streaming metadata.
        # Exact rational endpoints make this a diagnostic, not a fast guard.
        radius = F(0)
        if not (self.integral and n*self.peak**2 <= 2**53):
            adds = min(self.terms - 1, every - 1 + strips - 1)

            def gamma(k):
                return F(k, 2**53 - k)

            shift = int(self.anchor != 0)
            gs = gamma(adds + shift + int(not self.unit))
            gq = gamma(adds + 2*shift + int(not self.unit) + 1)
            radius = (gq + gs*(2+gs)) * F(q) / ((1-gq)*(n-1))
        center = (F(q) - F(s)**2/n) / (n-1)
        if center <= radius:
            return raw, 2
        for edge in (center - radius, center + radius):
            for y, z in zip(raw, rounded(edge)):
                if not math.isfinite(z) or abs(F(y) - F(z)) > TOL * F(z):
                    return raw, 2
        return raw, 0


def shifted(X, g, G, w, block):
    # For two moment cells and two updates per column, xtx_sums_init
    # uses this row interval, independent of the caller's input panels.
    every = BLOCK * max(1, math.ceil(INTERVAL * G / BLOCK))
    strips = (len(X) + every - 1) // every
    cells = [[Cell() for _ in range(X.shape[1])] for _ in range(G)]
    counts = [0] * G
    for start in range(0, len(X), block):
        for i in range(start, min(start + block, len(X))):
            if i and i % every == 0:
                for row in cells:
                    for c in row:
                        c.merge()
            f = 1 if w is None else int(w[i])
            if f:
                k = int(g[i]) - 1
                counts[k] += f
                for c, x in zip(cells[k], X[i]):
                    c.add(float(x), f)
    raw = np.empty((G, X.shape[1], 2))
    reason = np.empty(raw.shape[:2], dtype=int)
    for k, row in enumerate(cells):
        for j, c in enumerate(row):
            raw[k, j], reason[k, j] = c.finish(counts[k], every, strips)
    return raw, reason


def families(rng):
    N = 1025
    g = np.repeat(np.arange(1, 6), N)
    z = rng.normal(size=len(g))
    w = rng.integers(0, 5, len(g))
    first = np.arange(len(g)) % N == 0
    w[first] = 1
    yield "normal-offset-mixed", np.c_[z, 1e12+z, z * 10.**rng.integers(-12, 13, len(g))], g, 5, w
    yield "outlier-adjacent", np.c_[np.where(first, 1e9, z), 2.**53 + 2*(z > 0)], g, 5, w
    # The first six values stress squares, not the final standard deviations.
    yield "range", np.array([0., 2.**-600, 0., 2.**600, 0., 2.**-530,
                             0., 1e308, 1e308, -1.5e308, 1.5e308])[:, None], \
        np.repeat(np.arange(1, 6), [2, 2, 2, 3, 2]), 5, np.array([1, 2, 2, 3, 1, 1, 2, 3, 1, 1, 1])
    yield "special", np.array([2., .1, .1, 0., -0., np.nan, 2., 4., np.inf, -np.inf, 1., 2.])[:, None], \
        np.repeat(np.arange(1, 7), [1, 2, 2, 4, 2, 1]), 7, np.array([1, 2, 3, 1, 2, 0, 2, 1, 0, 1, 1, 0])
    # Same indicator in both anchor orders. No large allocation.
    yield "rare-zero", np.array([0., 1., 1., 0.])[:, None], np.repeat([1, 2], 2), 2, np.array([1, 2**27, 2**27, 1])


def equal_bits(a, b):
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))


def assess(name, order, X, g, G, w, mapped=None):
    X = np.asfortranarray(X, dtype=float)
    g = np.asarray(g, dtype=np.int32)
    w = None if w is None else np.asarray(w, dtype=float)
    exact = oracle(X, g, G, w)
    old = current(X, g, G, w, len(X))
    raw, reason = shifted(X, g, G, w, len(X))
    if mapped is not None:
        dense_ref, native = mapped
        equal_bits(exact, dense_ref)
        equal_bits(old, native)
    for block in (1 if len(X) <= BLOCK else 31, 4096):
        equal_bits(old, current(X, g, G, w, block))
        result, why = shifted(X, g, G, w, block)
        equal_bits(raw, result)
        np.testing.assert_array_equal(reason, why)

    # Replay the actual rows for uncertain groups, preserving the row order.
    retry = reason.any(axis=1)
    keep = retry[g-1]
    guarded = raw.copy()
    if retry.any():
        new_codes = np.cumsum(retry, dtype=np.int32)[g[keep]-1]
        guarded[retry] = current(X[keep], new_codes, int(retry.sum()), None if w is None else w[keep], 31)
        equal_bits(guarded[retry], old[retry])

    def failures(got):
        with np.errstate(invalid="ignore", over="ignore"):
            ok = (got == exact) | (np.isnan(got) & np.isnan(exact))
            tol = float(TOL) * np.abs(exact) + [math.ulp(0.), 0.]
            ok |= np.isfinite(exact) & np.isfinite(got) & (np.abs(got-exact) <= tol)
        return ~ok

    def worst(got):
        mask = np.isfinite(exact) & (exact > 0) & np.isfinite(got)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            return np.where(mask, np.abs(got-exact)/exact, 0.).max(axis=(0, 1))

    errors = [failures(a) for a in (old, raw, guarded)]
    assert not errors[1][reason == 0].any(), "A certified cell failed the independent oracle"
    if name == "rare-zero" and order == "sorted" and w is not None:
        assert raw[0, 0, 0] == 2.**-27 and exact[0, 0, 0] == 1/(2**27+1)
        assert errors[1][0, 0].all() and retry[0]
    counts = [len(X), int(keep.sum()), G, int(retry.sum()), reason.size,
              int((reason == 1).sum()), int((reason == 2).sum())]
    for bad in (*errors, errors[1] & ~errors[0]):
        counts.extend(bad.sum(axis=(0, 1)))
    maxima = np.concatenate([worst(a) for a in (old, raw, guarded)])
    mode = "packed" if mapped else "freq" if w is not None else "unit"
    report(name, order, mode, counts, maxima)
    return counts, maxima


def factors(rng):
    """Match stat_factor's compressed stream to the real mapped kernel and expanded oracle."""
    G = 4
    sorted_g = np.repeat(np.arange(1, G), 1025)
    ix = np.arange(len(sorted_g))
    for order, take in (("sorted", ix), ("random", rng.permutation(ix))):
        g = sorted_g[take].astype(np.int32)
        active = ((take % 97 != 0) & (g != 2)) | (g == 3)
        levels = active.astype(np.int32)
        keys = np.arange(1, G + 1)
        count = np.bincount(g[active], minlength=G+1)[1:]
        zeros = np.bincount(g, minlength=G+1)[1:] - count
        for kind, x in (("indicator", None), ("slope", 2.**40 + take % 5)):
            block = dict(names=["active"], codes=levels, positions=[1])
            if x is None:
                dense = active.astype(float)
                values, codes, freq = np.ones(G), keys, count
            else:
                block["values"] = [x]
                dense = np.where(active, x, 0.)
                values, codes, freq = x[active], g[active], np.ones(active.sum())
            D = XtX.from_blocks([block], n=len(g))
            native = [_core.stat_design(D._core_design(), op, g, G, THREADS) for op in STATS]
            assert all(a is not None for a in native), "Mapped kernel declined"
            mapped = oracle(dense[:, None], g, G, None), np.stack(native, axis=-1)
            yield assess(kind, order, np.r_[np.zeros(G), values][:, None],
                         np.r_[keys, codes], G, np.r_[zeros, freq], mapped)


def report(name, order, mode, counts, maxima):
    print(name, order, mode, *counts, *(f"{x:.6g}" for x in maxima), sep="\t")


if __name__ == "__main__":
    print(f"# threads={THREADS} core={_core.__file__}", file=sys.stderr)
    print("family", "order", "weights", "rows", "replayed_rows", "groups", "replayed_groups",
          "cells", "range", "bound",
          *(f"{kind}_{stat}" for kind in ("current_bad", "one_bad", "guarded_bad", "new_bad",
                                           "current_max", "one_max", "guarded_max") for stat in STATS), sep="\t")
    results = []
    rng = np.random.default_rng(1991)
    for family, X, groups, G, freq in families(rng):
        for order, take in (("sorted", np.arange(len(X))), ("random", rng.permutation(len(X)))):
            for w in (None, freq[take]):
                results.append(assess(family, order, X[take], groups[take], G, w))
    results.extend(factors(rng))
    counts, errors = zip(*results)
    report("total", "-", "-", np.sum(counts, axis=0), np.max(errors, axis=0))
