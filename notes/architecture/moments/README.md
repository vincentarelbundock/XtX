# Can prepared functions reuse the structured kernels?

**Keep the draft executor.** The existing structured kernels reached
main's speed on the eight warm factor cases when used with their usual
double arithmetic. All three proposed replacements failed a small
numerical example in R and Python. The patches here are experiments
only. They are excluded from package builds.

## Warm logistic steps

Median milliseconds for prediction, logistic arithmetic, score and
weighted Gram. [Raw timings](steps.tsv) include setup and the first
call separately. Main is the block at 4f94fb5e. The draft is the
prepared function at bfdd3f4c. Each experiment uses that same function.

| Language | Rows | Factors | Main | Draft | A | B | C | D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 200k | 1 | 0.922 | 0.668 | 0.494 | 0.745 | 0.649 | 0.658 |
| Python | 200k | 1 | 0.396 | 0.588 | 0.348 | 0.600 | 0.531 | 0.597 |
| R | 200k | 2 | 1.080 | 1.050 | 0.603 | 0.963 | 0.804 | 1.030 |
| Python | 200k | 2 | 0.509 | 0.945 | 0.458 | 0.818 | 0.690 | 0.920 |
| R | 5M | 1 | 12.063 | 17.056 | 11.219 | 17.882 | 15.394 | 17.477 |
| Python | 5M | 1 | 9.203 | 15.054 | 8.851 | 15.235 | 13.302 | 15.893 |
| R | 5M | 2 | 15.106 | 26.620 | 14.415 | 23.169 | 19.575 | 26.194 |
| Python | 5M | 2 | 11.812 | 23.693 | 11.506 | 20.055 | 17.369 | 22.956 |

* **A** connected the compiled row arithmetic to `xtx_tiles_collect`.
  Its structured route used the existing projection, score and Gram
  kernels in 2,048-row blocks. Expression evaluation kept its 64-row
  chunks. The adapter accepted one predictor, a score, an optional
  weighted Gram and an optional total. It tested the cost of executing
  this subset. It cannot replace the compiler's general reduction API.
* **B** added TwoSum residuals to the score and Gram cells, including
  numeric dot products and worker merges. Products still rounded to
  double. The pilot checked the range of the score and Gram weights and
  reran the draft path for unsafe values. The difference from A includes
  the cost of these checks.
* **C** used blocked double sums for nonnegative indicator weights and
  double dot products with compensated block merges for nonnegative
  numeric diagonals. It avoided redundant checks on the two outputs.
  Signed Gram weights triggered the draft fallback for the entire call.
* **D** kept the draft arithmetic and divided the same scratch space
  among live instructions. This let its panels grow beyond 64 rows.
  Changing panel length alone showed little consistent benefit.

A cleared the exploratory 1.10× screen in all 5M cases. B and C met
the 1.25× target only for the two R cases at 200k. C took 1.28–1.47×
main at 5M. We stopped before deriving marginal sums from joint tables.
That would introduce another change in summation order.

## Complete logistic fits

[Individual R fits](fits.tsv) include setup from a constructed design
with one factor, backtracking, solves and convergence. Main uses
XtX.fit's original objective. Prepared variants use the equivalent
function in [fit.R](../fit.R) with `--time` and `matched`. Each
process ran a warmup and 17 timed fits. Median times are in milliseconds.

| Rows | Main | Draft | A | B | C |
|---|---:|---:|---:|---:|---:|
| 200k | 42.7 | 29.4 | 24.2 | 26.8 | 28.7 |
| 5M | 459.9 | 509.9 | 454.3 | 512.0 | 503.1 |

Every fit converged with the same step and rejection counts as main.
The largest absolute coefficient difference was 3.9e-16. The small
difference between main and A at 5M is within run-to-run variation.

## Why none of A, B or C is safe to adopt

The usual benchmark references gave scaled differences below 5.2e-14.
The [targeted probes](precision.tsv) reveal two losses hidden by those
workloads.

1. Summing weights 1e16, 1 and −1e16 within one level gives zero in A.
   B and C retain the unit. A also failed with two additions of the
   largest double followed by one subtraction, whose result is finite.
2. A numeric column starts with 1 − 2⁻²⁷ and 1. Its score weights start
   with 1 + 2⁻²⁷ and −1. The exact dot product is −2⁻⁵⁴. A and B
   rounded the first product to 1, leaving zero for the sum. A residual
   for addition cannot recover bits already lost in multiplication.
   C produced zero for the score alone and −2⁻⁵⁴ when the signed Gram
   forced a fallback. The draft returned −2⁻⁵⁴ in both cases on this
   host with extended long double.

The adapter also routed a Gram requested alone through the draft.
Differences between separate and joint requests are failures of the
pilot's route selection. They do not imply that the underlying kernel
changes its own answer when an unrelated result is selected.

The regression in 42dae447 passed on the draft and failed on each
replacement in both languages. The draft's prepared test files passed
768 R checks and 76 Python tests. We did not rerun the full suites.
A future experiment should preserve product residuals or use wider
products where needed and isolate any retry to the affected reduction.

## Reproducing the experiment

The zero-context diffs record the private builds against bfdd3f4c.
Apply them only to a disposable copy of that revision using
`patch -p1 < path/to/A.patch` from its root. For B apply A then B.
For C apply A, B and C in order. D applies alone to the draft. All
four sequences were checked against the measured source files byte
for byte. Run `make sync` and rebuild both packages in isolated
libraries before measuring. These prototypes assume the benchmark
designs and are unsuitable for general package use.

Use [bench.R](../bench.R) and [bench.py](../bench.py) with `OUTPUTS=full`,
`METHODS=block` for main or `METHODS=prepared` otherwise, and set
`REVISION` to identify the build. The arguments were `f 200000 51`,
`fg 200000 51`, `f5 5000000 15` or `fg5 5000000 15`. We ran one
process at a time with core dumps disabled, four XtX and BLAS threads,
and affinity to CPUs 0, 2, 4 and 6.

We pooled all timed calls after one warmup per process. The initial
orders were main/draft/A, B/main and C/main. A second round used
C/B/A/D/draft/main. The first D run at 200k with one factor took about
6 ms in both hosts. We repeated D/draft/draft/D there and retained the
slow samples. The single-thread checks in [precision.R](precision.R)
and [precision.py](precision.py) used the same builds.
