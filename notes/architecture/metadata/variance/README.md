# A check on one-pass grouped variance

**Keep the compensated two-pass kernel in [groups.c](../../../../c/src/groups.c).**
The unchecked one-pass calculation lost accuracy. The diagnostic guard
recovered it by sending most input rows through the existing kernel again.

## Decision at `fb426043`

The [recorded results](../results/variance.tsv) were identical at requested
thread counts of one and four. Each run covered the same 24 cases and 172
group-column cells. The counts below are for one run.

| Calculation | Variance failures | SD failures | Worst relative error in variance | Worst relative error in SD |
|---|---:|---:|---:|---:|
| Production | 0 | 0 | 2.12 × 10⁻¹⁶ | 2.22 × 10⁻¹⁶ |
| One pass | 55 | 49 | 7.45 × 10⁻⁹ | 1 |
| One pass with replay | 0 | 0 | 2.12 × 10⁻¹⁶ | 2.22 × 10⁻¹⁶ |

The guard flagged 20 cells for range or sign and 86 for precision. One
flag retries the whole group. This sent 66 of 112 groups and 43,082 of
45,210 input rows back to production, including every group in the
normal, offset and mixed-scale cases. These are counts on deliberately
difficult inputs. They do not estimate retry rates in other workloads.
Failures can overlap between statistics. Relative errors exclude nonfinite
pairs, which the failure counts still check.

## Why the calculation fails

The first-observation shift can lose an important fraction of the answer
even when **every accumulated moment is exact**. Two levels of summation
cannot repair rounding in the final subtraction.

Take values 0 and 1, in that order, with frequencies 1 and
`N = 2²⁷`. The exact sample variance is `1/(N+1)`. With the first
value as anchor, both shifted sums equal `N`. In binary64,

```text
N² / (N + 1) = N - 1 + 1 / (N + 1)
```

The last term is just below half the spacing at `N-1`, so the quotient
rounds to `N-1`. Subtraction gives 1 and the candidate variance is
`1/N`. Its relative error is about **7.45 × 10⁻⁹**, versus the
4 × 10⁻¹⁶ tolerance in the repository's exact-reference examples.
The two frequencies also describe a compressed indicator with just one
inactive row. The script checks this example without expanding it.

A separate problem occurs for values 0 and 2⁻⁶⁰⁰. Their squared difference
underflows to zero. The sample standard deviation is still representable.
For 0 and 2⁶⁰⁰ the square overflows while the standard deviation is finite.
Testing that a proposed variance is finite and nonnegative cannot settle
either the cancellation error or the lost tiny difference.

## Run

Use a built checkout with its matching XtX extension importable, setting
`PYTHONPATH` if needed. The script needs NumPy and the existing package.
Run from the repository root. It sets XtX and BLAS thread limits before
the experiment and writes a tab-separated table to standard output.

```sh
ulimit -c 0
XTX_THREADS=1 python/.venv/bin/python notes/architecture/metadata/variance/compare.py
```

Repeat with `XTX_THREADS=4`. This sets a limit on production workers.
The largest call has 5,125 rows and three columns, too little work for
even two workers under the default 8,192 units per worker. The prototype
is serial Python. These records establish neither parallel execution
nor a speedup.

[compare.py](compare.py) drives the compiled `stat_new/add/next` loop for
both variance and standard deviation, including any requested extra passes.
The candidate shares group counts between columns and uses the
[two-level flush rule](../../../../c/src/rows.c) for two updates per column.
It skips zero frequencies before choosing the anchor. The script checks
the same result bits across full input, 4,096-row blocks and 31-row blocks
(single-row blocks for small examples). Input order can change the anchor.
Sorted and shuffled orders each get their own comparison.

The factor cases reconstruct the weighted input of
[`stat_factor`](../../../../c/src/tiles.c), then check the real
`stat_design` result and the exact expanded rows. The indicator uses counts
of zeros and ones. The varying slope uses a zero count followed by active
values in input order. The packed order always puts implicit zeros first.

## Reading the table

The independent oracle converts the actual binary64 inputs to integers
with a common power-of-two denominator. It computes the unshifted first
and second moments exactly. It rounds the variance once and rounds the
root independently with an integer midpoint comparison. Neither result
uses the candidate or XtX as a reference.

* Each `*_bad_var` or `*_bad_sd` counts failed group-column cells. The
  tolerance follows [test_statistics.py](../../../../python/tests/test_statistics.py)
  at relative error 4 × 10⁻¹⁶ with an additional one least subnormal for
  variance only. Empty or singleton groups and active nonfinite values
  require NaN. Infinities must agree. The guard requires exact zero for
  constant groups. The R [kernel checks](../../../../r/inst/tinytest/test_stat_kernel.R)
  also use 4 × 10⁻¹⁶ on their finite examples. These are test criteria.
  The current kernel makes no universal guarantee at that tolerance.
* `current` is the installed kernel. `one` is the unchecked shifted
  calculation. `new_bad` counts failures of the latter on cells where the
  installed kernel passes. `guarded` includes real replay with the installed
  kernel. Its existing errors, if any, remain visible. `*_max_*` is the
  worst relative error among finite pairs with a positive reference.
  Category mismatches count as failures but have no finite relative error.
* `range` and `bound` are counts of cells sent to replay for range or
  precision. A group replays if any column requires it. `replayed_rows`
  counts physical inputs, including compressed runs, before any internal
  retries. The script verifies that replayed results equal the original
  kernel bit for bit and fails if any accepted cell misses the oracle.
  The total pools all cases, orders and frequency modes.

## What the guard proves

This is a conservative diagnostic with exact rational bounds. It uses
only the candidate moments and running metadata. The oracle is separate.
Assume round-to-nearest binary64, gradual underflow and exact integer counts
through 2⁵³. Retry if a nonzero deviation, frequency product or square
leaves the normal range, or a varying group yields a nonpositive or
nonfinite candidate. Subnormal sums of binary64 values are exact on this
lattice. An overflowed sum cannot return to a finite value by addition.

Let `S, Q` be the true shifted sum and sum of squares with frequencies,
`s, q` their computed values and `m` the sum of frequencies.
A path has at most the additions in one strip plus one per subsequent
merge, and no more additions than the number of nonzero terms minus one.
For the first moment add one rounding for the shift unless the anchor is
zero, and one for a nonunit frequency. The second moment includes the
shift twice and one additional multiplication. For each depth `k`, set
`gamma(k) = k / (2^53 - k)`. Call the resulting bounds `gs` and `gq`.
For integral inputs with `m * max(abs(d))² <= 2^53`, all of these products
and partial sums are exact, so both bounds are zero.

Cauchy–Schwarz gives `|S| <= sqrt(m Q)` and
`|s - S| <= gs sqrt(m Q)`. Therefore `|s² - S²| / m <= gs (2 + gs) Q`.
Since `|q - Q| <= gq Q`, the exact sample variance lies in this interval.

```text
center = (q - s² / m) / (m - 1)
radius = (gq + gs (2 + gs)) q / ((1 - gq) (m - 1))
```

Both expressions here are evaluated exactly. Comparing the actual
floating-point answer to both rounded endpoints covers the last
multiplication, division, cancellation and square root. The reference
rounding and root are monotone, and the relative tolerance inequalities
hold throughout if they hold at both ends. A nonpositive lower endpoint
triggers replay. Constants and undefined results are handled directly.

For ordinary long groups the worst-case depth bound alone can exceed
the allowed error before subtraction. That is a limitation of this
certificate. A replayed cell can still have been accurate.
A production change would need an inexpensive tighter certificate,
access to the original rows for replay, and a measured end-to-end gain
including that replay. The threefold speed target remains unverified.
