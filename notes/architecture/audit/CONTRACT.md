# Numerical checks and performance after capture removal

See [the follow-up on factor accumulation](FACTORS.md) for newer
factor timings and the change to the worker merge. This comparison
records the earlier builds named below.

**Keep the stronger sums and keep the PR in draft.** Full R fits improved
over the previous draft. A warm step on two factors at five million rows
still takes 2.38 times main in R and 2.80 times main in Python. The
prepared DuckDB query also pays for protecting products. These are
different workloads. No general performance parity claim follows from
the fit timings.

## Complete fits

Four-thread R logistic fits in milliseconds. Each run starts with the
same existing design, a continuous predictor and a 100-level factor.
It includes preparing the objective, varying observation weights and
offsets, solving and backtracking. Trial calls request the objective and
score. Only steps needing curvature request the weighted Gram.

| Rows | Main | Previous draft | Revised | Main setup | Previous setup | Revised setup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200,000 | 40.34 | 23.75 | 22.56 | 0.41 | 2.91 | 2.80 |
| 5,000,000 | 436.69 | 496.14 | 463.57 | 21.81 | 35.38 | 34.69 |

[Raw fits](contract-fits.tsv) include iteration zero. Excluding that
warm-up gives 17 observations per median. Main was `4f94fb5e`, the prior
draft `bb7dd803` and the revised in-memory executor `e1bafc97`. Later
changes to DuckDB and rectangular products are outside this fit. At
five million rows the total gap fell from 59.45 to 26.88 ms. The setup
medians differ by 12.88 ms. Differences of medians describe scale only.

[A second run](contract-reverse.tsv) reversed the order using the final
production code at `60be59d5` and the same main reference trace. At 200k
the draft took 23.00 ms and main took 41.19 ms. At 5M the draft took
462.89 ms and main took 444.50 ms. Across both runs the draft took
about 44% less time at 200k and 4–6% more time at 5M. Peak RSS for the
entire process across all 18 fits was 252 vs 253 MiB at 200k and 714
vs 708 MiB at 5M, draft first in each pair. Each row of the second file
carries that process-wide peak, measured with GNU time.

All three builds converged in six and five iterations respectively, with
two rejections at both sizes and 15 and 13 evaluations. Maximum absolute
coefficient difference from main stayed below `4e-16`. Separate logistic
and Poisson traces compared every trial's coefficients, objective,
gradient and requested Hessian. The largest scaled discrepancies were
`6.28e-14` and `8.50e-14`. Both agreed on the two logistic tails at ±40.

## Warm calls

These are single logistic score and Hessian calls. They include the
prediction and probability calculation. They exclude setup, solving, the
objective value and the line search. The timing function uses
`mu * (1 - mu)` at ordinary inputs. The fit uses a stable expression
for the tails and shares its exponential with the objective.

| Workload | R main | R revised | Python main | Python revised |
| --- | ---: | ---: | ---: | ---: |
| 100 rows | 0.444 | 0.022 | 0.050 | 0.007 |
| 200k, one factor | 0.881 | 0.917 | 0.405 | 0.850 |
| 200k, two factors | 1.027 | 1.493 | 0.506 | 1.412 |
| 5M, one factor | 11.93 | 22.70 | 9.15 | 21.43 |
| 5M, two factors | 14.81 | 35.25 | 11.63 | 32.63 |
| Dense 2M × 10 | 18.02 | 21.55 | 16.45 | 15.86 |
| Dense 20k × 128 | 4.07 | 4.26 | 3.64 | 3.97 |
| Dense 4k × 512 | 8.04 | 8.99 | 8.05 | 9.48 |

[Raw steps](contract-steps.tsv) compare the main block with `60be59d5`.
Seven of eight factor comparisons at 200k or 5M exceed the proposed 1.25
ratio. The earlier R draft took 16.00 and 26.15 ms for the two 5M cases.
The revised run costs 6.70 and 9.10 ms more. This comparison includes all
changes since that draft. A separate process ran each method. Peak RSS
before the reference calculation was 400 vs 420 MiB in R and 342 vs 341
MiB in Python on 5M with one factor, rounded to the nearest MiB. The two
factor R run peaked near 407 vs 477 MiB. RSS includes the runtime, inputs,
snapshots and allocator. It does not isolate scratch space.

## Where the time goes

A cycles profile of the original full R fit attributed about 55% of the
samples to the row executor. Independent arithmetic loops can now use
OpenMP SIMD. Floating-point reductions retain their order. The short
five-million-row trial that reached 397 ms preceded the additional
accuracy work. Use the matched fits above for the decision.

A second profile of the warm R two-factor call put 77% of samples in
the executor. Updating indexed sums and corrections in extended precision
was expensive. A trial used fused multiply-add to retain the product
residual alongside the addition residual in one double. Hardware support
brought the step to about 28 ms, but the correction itself could swallow
a unit. With weights `(1e40, 1, -1e40)` and a column
`(1 + 2^-27, 1, 1 + 2^-27)`, both the score and its product with a unit
indicator returned zero. Both must be one. The trial was discarded.
Any further speedup must pass this test too.

## Which answers changed

- A dense score previously took a different route when selected alone.
  It now uses the same compensated dot product inside a joint call and on
  its own. Mapped numeric products and scalar sums retain corrections
  through worker merges. Exact selection checks include interactions,
  signed weights, rectangular products and a partial final tile.
- Ordinary dense score tests now require the known exact sum for each
  permutation of `(2^54, -2^54, 1)`. In the R test the BLAS reference
  returned zero for 5,494 of 8,193 columns. The revised code returned
  one throughout. A matrix of responses uses the same checked rectangular
  product as two dense designs. Dense prediction keeps the whole BLAS call.
- After a dense matrix product the executor estimates cancellation risk
  with column norms under absolute weights. A small entry relative to
  that scale gets recomputed using compensated extended arithmetic. This
  screening rule can miss smaller errors and can trigger many retries on
  nearly orthogonal columns. It gives no uniform relative error bound.
- Both hosts passed the [binary rational checks](oracle.py). Maximum
  scaled error was below `1.014e-15` for dense and `1.895e-16` for factor
  designs. Near collinearity raised the discrepancy against independent
  QR and SVD fits to `1.59e-7` and `1.86e-8`. See [the contract](NUMERICS.md)
  for the separate acceptance criteria and platform limitations.

## DuckDB

Prepared sums already retained the unit in `1e20 + 1 - 1e20` by adding
integral parts separately. That alone lost the residual in
`(1 - 2^-27) * (1 + 2^-27) - 1`. A split of each operand now lets both
SQL stages sum the multiplication error separately. The score and Gram
off-diagonal recover `-2^-54`. Tests also cover the product of grouped
scores, output selection and a live overflow masked by a sigmoid.

| R, 200k rows, 3 columns | Previous draft, ms | Revised, ms |
| --- | ---: | ---: |
| Score | 19.30 | 30.48 |
| Score and signed Gram | 59.76 | 101.66 |
| Clustered product, 3,000 groups | 23.95 | 39.32 |

[Raw SQL runs](contract-sql.tsv) give 11 calls after warm-up, including
query construction and retrieval. [The scan probe](fusion.R) still
observed one statement, one scan and one row returned for both the joint
request and the clustered product. Ordinary calls issued three statements
with two scans and two returned rows. The extra arithmetic adds SQL text
and work per cell. Fractional cancellation, extreme products, conversion
to double and ordinary SQL aggregates remain limitations. Other dialects
and systems where long double equals double remain open in
[issue #43](https://github.com/vincentarelbundock/XtX/issues/43).

## Verification

The final R run recorded 28,936 checks in 160 files with zero failures.
Python reported 4,805 passes, 344 skips and 83 warnings. The independent
[estimator tests](../validation/README.md) passed in both languages in
memory and on DuckDB. The [downstream rehearsal](../downstream/README.md)
used a disposable copy of XtX.fit. Core synchronization passed.

## Reproduce

Linux x86-64, AMD Ryzen AI 7 PRO 450, GCC 15.3, R 4.5.3 and Python
3.15.3. Use one process at a time with `ulimit -c 0`, CPUs 0, 2, 4, 6
and four XtX and BLAS threads. Each build ran separately, main first.
Medians on one host can move with load, CPU frequency and garbage
collection. The second full-fit comparison reversed the order.
The previous draft warm runs were a separate follow-up.

- For [fit.R](../fit.R), run `--time 200000 matched --reference` on main
  with the XtX.fit objective available. Reuse its `XTX_TRACE` file for
  both drafts, dropping `--reference`. Repeat with a fresh trace at
  5,000,000. For the second comparison run the draft with the existing
  trace first, then main writing a fresh trace. Record the peak RSS of
  each process with GNU time (`%M` in KiB). Use the one-thread mode for the trial traces.
- For warm calls use the [benchmark workers](Benchmarks.md) from
  `da3c1a3c`, which still accept `METHODS=block`. Use `METHODS=prepared`
  on the drafts and `OUTPUTS=full` for both. Use 101 repetitions at
  100 rows, 11 above 500,000 and 21 elsewhere.
- Run [sql-cost.R](sql-cost.R) with `R_LIBS` selecting each installation
  and `REVISION` labelling it. The fixture checks the results against
  an independently constructed dense matrix before timing.
