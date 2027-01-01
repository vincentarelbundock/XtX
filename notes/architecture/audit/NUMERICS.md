# Numerical contract and evidence for #43

**A faster implementation loses if it loses a represented unit, changes a
trial step because an unrelated output was requested, or hides a live
nonfinite intermediate.** Matching fitted coefficients alone missed all
three risks. This is a proposed release contract with regression tests.
[Issue #43](https://github.com/vincentarelbundock/XtX/issues/43) remains
open for portability, wider conditioning and backend coverage.

See the [intercept checks](MARGINS.md), [factor accumulation](FACTORS.md)
and [checks across backends](CONTRACT.md).

## What to require

| Property | Rule | Scope of the evidence |
| --- | --- | --- |
| Structure | Match axes, order, rank, labels, group keys and empty results exactly. A symmetric self-product must mirror its triangle exactly. | Check both bindings. Compare to a dense design built independently, including contrast coding. Symmetry does not apply to rectangular products. |
| Output selection | Requesting another output, changing order or retrying a different accumulator must preserve the same arithmetic for an existing output at fixed settings. | Compare exactly for repeated calls and the cancellation fixtures. For ordinary comparisons involving different algorithms use the error bounds below. No blanket claim of identical last bits across all paths. |
| Finite arithmetic | Preserve the small exact cases below, including the sign of a nonzero tail. A correctly rounded zero after underflow is different from early loss of a representable tail. | Current evidence comes from Linux with wider long double. A tolerance that also passes zero is inadequate here. |
| Invalid arithmetic | Prepared execution must report an active invalid input or intermediate even if a later operation would mask it. A mathematically unused output must be safe to omit. | A live overflow followed by a bounded sigmoid errors. Selecting only the independent finite expression succeeds. Ordinary operations can fall back to host handling of missing and nonfinite values. |
| Range | If a partial sum overflows, try to preserve a representable final answer. If the final answer is outside double range, a prepared call must report failure. Ordinary arithmetic can produce signed infinity according to host rules. | Check both a recoverable overflow and an overflowing final result. A double-only exponent range can defeat a wide retry. |
| Fits | Check the objective, score, curvature, trial steps, convergence, estimates and uncertainty. Compare derivatives to finite differences and uncertainty to independent factorizations. | Compare decisions exactly on deterministic traces. Use problem-specific tolerances for independent optimizers. |

For a routine scalar reference `r`, measure `abs(x-r)/(1+abs(r))` and
take the **maximum** over entries. This bounds absolute error near zero
and approaches relative error for large values. Compare finiteness and
dimensions first. Do not average large mistakes away. The small exact
reference experiment requires a value below `2e-13`. The [complete
estimators](../validation/README.md) use `2e-9` by default, with separate
limits for optimization and finite differences. These are test limits,
not error bounds for arbitrary dimensions, condition numbers or BLAS.

## Floating-point builds and missing values

The [shared header](../../../c/include/xtx_core.h) rejects fast math,
finite-only math and reassociation when the compiler advertises them.
On GCC 15.2 the old range scan compiled with `-ffast-math` accepted
NaN, infinity and negative infinity as finite. The normal build rejected
all three. The [build check](../../../.github/workflows/sync.yml)
compiles the header at `-O3` and requires a diagnostic for each unsafe
GCC mode. The guard cannot detect an external library's build flags.

For ordinary R operations, a missing value and an undefined calculation
can produce different results in `is.nan()` even when both pass `is.na()`
and `all.equal()`. For example, a score with a response containing both
`NA_real_` and `NaN` returned NaN in XtX and NA in base R on this
machine. The [fallback](../../../r/R/algebra.R) now asks base R to
recompute the missing cells of local crossproducts and column sums
in column panels. The [tests](../../../r/inst/tinytest/test_mixed_missing.R)
compare both masks and the signs of infinities to the same operation
on a dense matrix on the current platform. The number of classification
differences in a separate probe fell from 35 to zero in 192 comparisons.
All 120 ordinary Python comparisons against NumPy agreed. The R
prediction API still requires finite coefficients.

A live division can turn an infinite divisor into zero, and a comparison
can turn an invalid quotient into a boolean. The [R](../../../r/inst/tinytest/test_prepared.R)
and [Python](../../../python/tests/test_prepared.py) tests require the
prepared program to report the invalid arithmetic, allow an independent
score alone, then accept fresh valid inputs. DuckDB also checks live
expressions. The spelling of its errors can vary with the failing operation.

## Data ownership

R captures model-frame vectors when constructing a design. A by-reference
update with `data.table::set()` on a data frame or data table can otherwise
change a column after validation. A whole matrix can remain borrowed.
Its validation cannot be reused across independent bindings.
Python rechecks borrowed arrays, including read-only views backed by
writable arrays, and retains private data for QR and prepared calls.
Updating a borrowed column between calls previously left
`design_finite()` true after the column acquired a NaN. See the
[R](../../../r/inst/tinytest/test_alloc.R) and
[Python](../../../python/tests/test_blocks.py) tests. Concurrent mutation
during a call and direct writes to internal storage are outside this contract.

## Single-vector predictions

An ordinary unscaled projection and a projection in a prepared function
share the [row engine](../../../c/src/tiles.c) for eligible designs. It
accumulates the absolute contributions alongside each prediction in one
pass. For `k` terms, the first-order estimate of absolute rounding error
is `(k + 2) * epsilon * sum(abs(x * b))`. The engine repeats a row with
compensated long-double arithmetic if that estimate threatens half the
significand, using `sqrt(epsilon)` as the relative precision target.
The screen also covers nonfinite partial sums and products near the
underflow limit. General sparse rows already decoded as individual
entries use the wide accumulator directly. An all-zero coefficient
vector still requires checking borrowed dense entries.

With a row of ones, the coefficients `[2^60, 1, -2^60]` now give 1.
Appending a fourth coefficient of 4096 gives 4097. Both are checked
against exact answers in [R](../../../r/inst/tinytest/test_accuracy.R)
and [Python](../../../python/tests/test_accuracy.py) at one and four threads.
The separate multi-column prediction and callback kernels are unchanged.
This screen estimates risk. It gives no general correct-rounding guarantee.
For example, the nested cancellation in `[2^70, 2^140, 1, -2^140, -2^70]`
can still lose the unit in the correction itself. The transpose product
also lost it in our probe. Recovery from exponent overflow depends on the
platform's long-double range. See the [paired timings](../study/accuracy-cost.md).

## Numeric columns beside factors

A mapped factor design can contain ordinary numeric columns. A term
with one numeric operand and the row weights is a dot product, with or
without a level index. Both forms now keep the product rounding residual
on machines that support the paired accumulator. A range failure replays
the affected output with wide arithmetic on all workers. In the
[R](../../../r/inst/tinytest/test_accuracy.R) and
[Python](../../../python/tests/test_accuracy.py) tests one response
needs a wide replay to preserve a unit between opposite large values.
The other retains −2⁻⁵⁴ from (1 + 2⁻²⁷)(1 − 2⁻²⁷) − 1 on machines with
extra precision. Each result also agrees with the response on its own.

## Compressed group variances

For an unweighted indicator, the observations of a group are fully
described by the counts of zeros and ones. For a varying slope, the
inactive rows contribute zeros and the active rows retain their original
values and order. Each column and group gets a separate accumulator.
Giving the implicit zeros first can change the centering origin and the
last bits. The [two passes](../../../c/src/groups.c) still use shifted
values, compensated summation and retries for extreme magnitudes.

The number of rows must fit the exact integer range of a double, and
the combined group and column index must fit an int. The existing
reduction memory budget applies to the scratch space. Weighted cases
and unsupported layouts still use the ordinary column panels.

The [R](../../../r/inst/tinytest/test_stat_panels.R) and
[Python](../../../python/tests/test_stat_panels.py) checks cover
absent and singleton groups, constant indicators, interactions and
offsets of 2⁴⁸. Python computes reference variances with exact integers
and fractions. A separate run on 16 datasets checked 6,144 results
across both languages, one and four threads, variance and standard
deviation. The largest relative difference from the reference for
positive finite entries was 3.34 × 10⁻¹⁶ or less. Exact zeros and
missing results were checked separately.

## What failed and what changed

* With a two-level factor, a score and its equivalent mixed product with
  a dense column of ones disagreed on `1e20 + 1 - 1e20`. The general sum
  lost the unit. Merely switching from double to an extended mantissa
  cannot recover it. The general path and mapped indicator sums now retain addition
  residuals through the worker merge. Unit indicators and plain sums
  can keep two doubles together and retry a range failure in a wider
  accumulator. Eligible indexed numeric products and dense scores
  accumulate the rounded value and multiplication residual separately
  through the worker merge. Other numeric mapped products retain an
  addition correction alongside the wide sum.
* On eligible x86-64 Linux builds with glibc, GCC and hardware FMA, the dense score
  processes four rows at a time. Each lane keeps separate corrections
  for additions of rounded products and their multiplication residuals.
  The lanes fold into the same accumulator as indexed products. A
  nonzero product outside the interval from `n * DBL_EPSILON` to its
  reciprocal, including a product rounded down to zero from two
  nonzero operands, triggers a wide retry for that score on every worker.
  The wide route is the default on other builds. The
  [R](../../../r/inst/tinytest/test_matrix_term.R) and
  [Python](../../../python/tests/test_matrix_term_products.py) cases
  test 131,075 rows, opposite products at the two ends, a residual of
  2⁻³⁰ in one score when another retries, and a product residual of −2⁻⁵⁴
  on systems with extra mantissa bits. This screen cannot guarantee
  correct rounding for every input.
* A full, contiguous double response lets each worker run the dense
  score over its entire range. Combining fewer partial sums can change
  the last bits. The product corrections and range retry above still
  apply. Grouped dense scores keep the wide sum and its correction
  together across all tiles. Only their memory layout changes. The
  [R](../../../r/inst/tinytest/test_matrix_term_groups.R) and
  [Python](../../../python/tests/test_matrix_term_products.py) checks
  recover 1, −3 and 2 between opposite 10²⁰ contributions in three
  interleaved groups at one and four threads, including when the
  score is the only selected output.
* The [range scan](../../../c/src/structured.c) tests finiteness
  independently of the minimum and maximum. Zero contributes to
  neither bound, so an all-zero input has bounds (+∞, 0). The
  [boundary tests](../../../r/inst/tinytest/test_scale_bounds.R)
  move one exceptional value among signed zeros to check vector
  lanes and the scalar tail. The compiler may also run this loop
  entirely in scalar arithmetic.
* A second discrepancy was visible only through ordinary dispatch. The R
  score and Python weighted factor Gram could lose a unit even at `1e16`.
  The first R fix sent one vector through the stronger path. That made
  extracting the same column from a matrix change the answer. It also
  broke exact agreement between column sums and multiplication by ones.
  The C adapter now binds implicit ones, single responses and batches of
  factor responses to the same reductions. Host-specific row order is
  explicit. Numeric matrix operands retain packed BLAS. The first Python
  route intercepted numeric interactions too. Its BLAS test caught this.
* [R](../../../r/inst/tinytest/test_accuracy.R) and
  [Python](../../../python/tests/test_accuracy.py) exercise six and
  131,072 rows at one and four requested threads, with positive and
  negative entries, both mixed orientations, groups, selected results and
  a separate worker boundary. A 129-column test reverses the sign at the
  first column after the native instruction limit. The answer must be
  exactly one for the first level and minus three for the other, with
  signs reversed in that last column.
* Grouped DuckDB sums on the fixture must be exactly 1 and 0.25. Their
  clustered product must be 1.0625. The [renderer](../../../c/src/sqltext.c)
  adds the integer parts as BIGNUM and uses `fsum` on the remainders.
  Each stage also sums a correction for multiplication. Fractional terms,
  product corrections and conversion to double can still round.
  Keep different grouping keys separate and test a combined request
  against its separate results. Never resume an issued query by guessing
  how to merge its SQL text.

## Independent checks

Run with the current installations from the repository root.

```sh
ulimit -c 0
export R_LIBS="$PWD/.arch/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python/.venv/bin/python notes/architecture/audit/oracle.py
Rscript --vanilla notes/architecture/moments/precision.R
python/.venv/bin/python notes/architecture/moments/precision.py
bash notes/architecture/memory.sh
```

[oracle.py](oracle.py) converts each binary64 input to a rational before
any multiply or sum. It rounds only the final reference entries and
writes 17-digit values for [oracle.R](oracle.R). The 48-row fixture
covers a projection, quadratic diagonal, score, signed symmetric and
rectangular products, grouped scores and their cross-product. It also
checks that factor expansion matches the explicit matrix. Reusing one
decoder on both sides of an adjoint identity would miss a wrong contrast.

Both hosts checked direct products, the score and weighted block, and
selected prepared products at one and four requested threads. Maximum
scaled gaps were `1.014e-15` for dense and `1.895e-16` for factor inputs
(rounded up). The tiny fixture need not activate four workers. A fourth
column almost duplicating the second gave a condition number of 28,119.
Solving normal equations and computing classical standard errors gave
maximum scaled gaps of `1.59e-7` against QR in R and `1.86e-8` against
SVD in Python, below the fixture limit of `5e-6`. Forming a Gram squares
the condition number. Use QR or SVD for difficult fits. These results
give no protection for a rank-deficient system.

The precision probes returned the same four answers for the score and
cross-product, alone and together, in each host.

| Input pattern | Required result here |
| --- | ---: |
| `1e16 + 1 - 1e16` | 1 |
| `max + max - max` | Largest finite double |
| `2^-1074` and zeros | Smallest positive subnormal |
| `(1-2^-27)(1+2^-27)-1` | `-2^-54` |

[R](../../../r/inst/tinytest/test_prepared.R) and
[Python](../../../python/tests/test_prepared.py) also test extreme tails
through ±700. Python separately probes ±740 and ±1000. A stable
logistic curvature uses the product of opposite tails. At 40, computing
the smaller tail by subtraction can turn the entire curvature into zero.
The [actual objective trace](../fit.R) agreed at ±40. The largest scaled
difference anywhere in 15 evaluations was `6.28e-14` for logistic and
`8.50e-14` for Poisson. Each optimizer took six iterations with two
rejected trials on both builds.

## What remains open

The tested long double has 64 significand bits and maximum binary exponent
16,384. Run the residual and overflow fixtures where long double equals
double, on Accelerate and a second BLAS, and across more thread counts.
Some current tests explicitly skip wider arithmetic assertions there.
If the product rounds first, a more accurate sum alone cannot repair it.
Decide whether to require a portable product residual and scaled range
fallback before guaranteeing those cases everywhere. Test fractional
cancellation, huge grouped products and empty groups independently on
each SQL dialect. Measure peak scratch separately from interpreter and
database memory. See [timings and costs](PERFORMANCE.md).
