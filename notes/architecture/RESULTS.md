# What the prepared function experiment established

**Keep the experiment private and the planner in place.** Compiling a
restricted ordinary function once saves substantial time on small calls.
The [dense product follow-up](WEIGHTED.md) now shares a weighted update
between ordinary and compiled calls and one row executor across both
languages. The branch still has two ways to discover operations and a
real cost for taking ownership of data. A general speedup for large
models and a lower maintenance burden remain unproven.

The [later comparison with main](COMPARISON.md) times two separate builds.
The comparator on this page is the block implementation in the same build.
The branch began at `bcdb4323`. These measurements do not compare
against a separate build of a later main branch.

The timing sections below cover the first round. See the
[follow-up measurements](WEIGHTED.md) for results after consolidation
at `cbb655ae`, including the Python fits.

## Time to convergence

These are medians in milliseconds for weighted logistic regression in R
with one numeric variable, a factor with 100 levels and an intercept.
Both sides use the same simulated inputs and Newton driver. We include
method-specific setup, matrix solves and every line search, starting
with an existing design. Both sides rejected two trials. There were 15
product calls over six iterations at 200,000 rows and 13 over five at
five million rows.

| Rows | Prepared arithmetic | Block total | Prepared total | Block setup | Prepared setup | Prepared wins |
|---|---|---:|---:|---:|---:|---:|
| [200k](matched200000.tsv) | Matched | 68.65 | 37.37 | 0.57 | 5.61 | 16/17 |
| [5M](matched5000000.tsv) | Matched | 551.39 | 599.52 | 31.68 | 61.52 | 7/17 |
| [200k](fit200000.tsv) | Separate tails | 49.81 | 33.65 | 0.53 | 5.78 | 15/17 |
| [5M](fit5000000.tsv) | Separate tails | 530.50 | 669.05 | 37.21 | 66.80 | 1/17 |

The block calls `XtX.fit`'s actual `xo_products()` with its one-exponential
objective. In the matched runs both sides reuse `exp(-abs(eta))` for
loss, score and curvature and apply a numeric mask based on `eta < 0`.
All final coefficients were identical. The earlier example calls
`plogis` on each tail and uses another exponential for the loss. Its
largest coefficient difference was 2.78 × 10⁻¹⁶. The matched variant
also uses the downstream masking of inactive responses at setup.

Each run used seed 2027, four threads and 17 alternating pairs after a
warm-up pair. The two runs were separate experiments at `35634a37` and
`7995ae4f`. Even the block timings varied. The change between runs cannot
be attributed entirely to arithmetic. With matched arithmetic at 5M the
median time within each fit excluding setup was 524.26 ms for the block
and 484.36 ms prepared. Medians of components need not add up to the
median total. A reliable win on large fits remains unproven.

## What preparation costs

[Changing coefficients](series.tsv) on the 5M one-factor design with
four threads in R gave the following cumulative times. This simpler
workload uses the full step in the grid below, without a line search.
Each batch includes a fresh preparation.

| Calls | Block ms | Prepared ms |
|---:|---:|---:|
| 1 | 16.70 | 57.29 |
| 5 | 86.25 | 121.89 |
| 25 | 444.95 | 452.93 |

Prepared won 7 of 17 batches at 25 calls. Setup took 233.19 ms in the
warm-up and a median 42.58 ms in measured batches, ranging from 17.46 to
157.84 ms.

[Instrumented R timings](preparation.tsv) at `d927ddf4` started with an
already validated design. Each column shows a separate median in ms over
17 warm trials on one thread. Garbage collection overlaps other columns.

| Rows | Total | Translation | Layout copy | Variable copy | Fixed copy | Validation | GC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.757 | 0.668 | 0.008 | 0.005 | 0.003 | 0.025 | 0 |
| 200k | 1.590 | 0.664 | 0.009 | 0.260 | 0.171 | 0.252 | 0 |
| 5M | 37.134 | 0.655 | 0.011 | 21.333 | 9.078 | 5.280 | 6 |

The numeric variable, integer factor and double response account for
about 100 MB of copied data at 5M. Validation alone does not confer
ownership. The [R design contract](../../r/R/design_matrix.R) explicitly
allows in-place source edits to change the design. A mutable array can
also have other writable views in Python. Reusing a cached verdict as a
guarantee of immutability would put results at risk.

### Binding to owned data

At `1ec333f5` we separated ownership and binding. Each trial creates an
owned snapshot and compiles the same ordinary function twice against
it. Each binding includes source checks, translation, output selection
programs and construction of a usable callable. Neither binding reads
original observations. The following are one-thread medians over 17
trials per case, after one warm-up, in [R](bindingR.tsv) and
[Python](bindingPython.tsv). The scripts release previous snapshots
outside each timed interval. GC can still occur inside the interval.

| Host | Rows | Ownership ms | First bind ms | Second bind ms |
|---|---:|---:|---:|---:|
| R | 100 | 0.054 | 0.566 | 0.555 |
| R | 200k | 1.011 | 0.765 | 0.627 |
| R | 5M | 36.399 | 1.093 | 0.613 |
| Python | 100 | 0.014 | 0.088 | 0.081 |
| Python | 200k | 0.209 | 0.100 | 0.085 |
| Python | 5M | 9.313 | 0.256 | 0.103 |

At 5M, all 17 second bindings in each language were below 1 ms. The
first R binding after a large copy missed that target. The one-shot
API still pays for ownership. Keeping a previous snapshot live during
another 5M acquisition raised median R ownership time to 133 ms in a
preliminary run. This makes ownership lifetime a real modeling cost.
The convergence measurements above predate this separation and include
a fresh snapshot per fit.

## Warm full-step results

All 16 factor comparisons met the proposed 1.25 prepared-to-block
limit. Ratios ranged from 0.392 to 1.130. The largest dense ratio was
1.220. At 100 rows, prepared calls added less than 0.02 ms relative to
the R callback and less than 0.005 ms relative to the prebound Python
interpreter. A [second factor grid](shared.tsv) after sharing instruction
construction at `9c89233d` passed all 16 cases again, with ratios from
0.529 to 1.069. These are engineering checks on this machine, separate
from the direct-algebra decision in the dispatch experiment.

## How to read the comparison

All times are in milliseconds. The full step evaluates a projection, logistic
probabilities, a score and a weighted Gram. Each method computes the row
weights from scratch using the literal `p * (1 - p)`. The separate accuracy
and optimizer checks use stable tails and include a scalar likelihood.
The timing grid contains no linear solves.

- **Direct** runs ordinary algebra. **Block** uses the current
  `design_fuse()`. **Prepared** calls the function after preparation.
  **Ratio** divides the prepared median by the block median.
- **Engine** in R uses a handwritten C callback through `xtx_tiles.h`.
  In Python it calls the native interpreter with inputs already bound.
  This isolates Python wrapper costs. It gives no estimate of a handwritten
  Python extension's advantage over the interpreter.
- **Gradient only** requests that subset from the prepared step. **Setup**
  is a single measurement including translation and snapshots, after
  design construction. It is sensitive to allocation and garbage collection.
- The Python dense direct full step was omitted to limit work on the
  shared machine. The block, prepared and prebound timings are included
  on those designs. The dash marks the omitted measurement.

| Design | Host | Threads | Direct | Block | Prepared | Ratio | Engine | Gradient only | Setup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 factor, 200k | R | 1 | 5.008 | 2.925 | 2.046 | 0.699 | 1.558 | 1.354 | 4.91 |
| 1 factor, 200k | R | 4 | 3.949 | 1.751 | 0.686 | 0.392 | 0.473 | 0.478 | 5.05 |
| 1 factor, 200k | Python | 1 | 3.729 | 1.687 | 1.609 | 0.954 | 1.557 | 1.230 | 1.56 |
| 1 factor, 200k | Python | 4 | 3.180 | 0.812 | 0.693 | 0.854 | 0.566 | 0.426 | 1.48 |
| 2 factors, 200k | R | 1 | 7.533 | 4.013 | 2.802 | 0.698 | 2.334 | 1.708 | 4.54 |
| 2 factors, 200k | R | 4 | 6.119 | 2.264 | 1.119 | 0.494 | 0.845 | 0.811 | 5.10 |
| 2 factors, 200k | Python | 1 | 4.666 | 2.578 | 2.242 | 0.870 | 2.168 | 1.596 | 2.49 |
| 2 factors, 200k | Python | 4 | 3.422 | 1.503 | 1.202 | 0.800 | 1.141 | 0.837 | 2.26 |
| 1 factor, 5M | R | 1 | 162.794 | 51.326 | 49.037 | 0.955 | 41.763 | 32.041 | 236.54 |
| 1 factor, 5M | R | 4 | 136.907 | 16.278 | 14.930 | 0.917 | 12.948 | 9.404 | 232.70 |
| 1 factor, 5M | Python | 1 | 71.867 | 38.196 | 39.301 | 1.029 | 38.793 | 28.891 | 12.04 |
| 1 factor, 5M | Python | 4 | 59.488 | 11.861 | 11.314 | 0.954 | 12.116 | 7.133 | 12.04 |
| 2 factors, 5M | R | 1 | 173.266 | 63.781 | 62.771 | 0.984 | 56.017 | 37.709 | 151.28 |
| 2 factors, 5M | R | 4 | 133.941 | 20.160 | 19.362 | 0.960 | 17.184 | 12.289 | 154.26 |
| 2 factors, 5M | Python | 1 | 85.658 | 50.537 | 51.176 | 1.013 | 51.899 | 33.801 | 15.59 |
| 2 factors, 5M | Python | 4 | 63.179 | 16.507 | 18.653 | 1.130 | 18.042 | 11.150 | 16.06 |
| 1 factor, 100 | R | 1 | 0.186 | 0.581 | 0.042 | 0.072 | 0.025 | 0.033 | 3.74 |
| 1 factor, 100 | R | 4 | 0.187 | 0.587 | 0.044 | 0.074 | 0.025 | 0.033 | 4.05 |
| 1 factor, 100 | Python | 1 | 0.027 | 0.060 | 0.008 | 0.134 | 0.004 | 0.007 | 0.52 |
| 1 factor, 100 | Python | 4 | 0.027 | 0.059 | 0.008 | 0.135 | 0.004 | 0.007 | 0.51 |
| 2M × 10 | R | 1 | 212.107 | 59.265 | 57.875 | 0.977 | 45.285 | 28.710 | 337.88 |
| 2M × 10 | R | 4 | 206.173 | 27.344 | 22.276 | 0.815 | 13.008 | 12.872 | 304.60 |
| 2M × 10 | Python | 1 | — | 53.101 | 53.658 | 1.011 | 54.321 | 26.112 | 19.12 |
| 2M × 10 | Python | 4 | — | 28.385 | 34.620 | 1.220 | 32.299 | 13.221 | 19.23 |
| 20k × 128 | R | 1 | 26.472 | 12.390 | 10.910 | 0.881 | 9.447 | 3.591 | 140.49 |
| 20k × 128 | R | 4 | 17.176 | 9.177 | 8.197 | 0.893 | 6.304 | 2.798 | 153.16 |
| 20k × 128 | Python | 1 | — | 11.290 | 11.218 | 0.994 | 10.994 | 3.355 | 6.19 |
| 20k × 128 | Python | 4 | — | 8.975 | 8.405 | 0.936 | 8.191 | 3.139 | 7.07 |
| 4k × 512 | R | 1 | 48.543 | 26.401 | 23.352 | 0.884 | 22.063 | 3.045 | 139.51 |
| 4k × 512 | R | 4 | 20.151 | 11.935 | 9.720 | 0.814 | 9.370 | 2.698 | 140.90 |
| 4k × 512 | Python | 1 | — | 22.781 | 22.479 | 0.987 | 22.409 | 2.727 | 5.55 |
| 4k × 512 | Python | 4 | — | 18.421 | 18.263 | 0.991 | 17.992 | 2.312 | 4.94 |

## Method and data

[Raw grid](grid.tsv) and [25-call batches](series.tsv) were generated
with the function interface at `d927ddf4`. The [scripts](README.md#reproduction)
use seed 33 in each host. Random draws differ between languages. Each
method within a case receives the same data. The one-factor model has
100 levels, or 20 for the small case. The additional factor has 30.
Each factor formula includes one numeric term and an intercept.

This was one Linux machine with an AMD Ryzen AI 7 PRO 450, R 4.5.3,
Python 3.15.3, NumPy 2.6.0 and SciPy 1.18.1. Each case ran in a fresh
process with equal XtX and BLAS thread budgets. After the first call,
the scripts alternated forward and reverse method order for 61 warm
observations at 100 and 200,000 rows and 17 elsewhere. Workers ran one
at a time. A case interrupted by competing jobs was discarded and
restarted. The raw grid records medians, extrema, every warm sample,
construction, first call, checksums, scaled errors and a shared
process high-water mark for memory across all methods in that worker.

The scripts compare the first results to direct projections and
square-root-weighted products. For large factors these references
reuse XtX operations to avoid huge dense matrices. Small correctness
tests also compare against independently built dense references. The
maximum scaled difference in the grid was 2.80 × 10⁻¹³, measured as
`abs(result - reference) / (1 + abs(reference))`.


## What is shared and what is still duplicated

The [block planner](../../c/src/plan.c) and the
[prepared compiler at that revision](https://github.com/vincentarelbundock/XtX/blob/a6159ccc/c/src/recipe.c) now use the same
`xtx_row_load`, `xtx_row_apply` and `xtx_row_program`. This shares
operand numbering, input packing, arity, type and shape bookkeeping
and the instruction format read by the [tile engine](../../c/src/tiles.c).
The block still discovers groups of reductions and handles fallbacks.
The prepared path starts from explicit parameters and named outputs,
then compiles the subsets a caller can select.

It would be unsafe to replay an arbitrary captured block as a reusable
function. [R](https://github.com/vincentarelbundock/XtX/blob/77166d73/r/R/graph_plan.R) can give equal external values a
single slot. [Python](../../python/src/XtX/_plan.py) can give two names
for the same array a single slot. Two equal initial inputs can vary
independently later. Host control flow can also choose different
operations at each evaluation. A reusable program needs explicit input
identities and output dependencies.

The comparison instruction was a small test of the maintenance cost.
Supporting `eta < 0` in ordinary functions required changes to the
[R translator](../../r/R/prepared_function.R), the
[Python translator](../../python/src/XtX/_prepared.py) and the C
instruction mapping and mask checks in `recipe.c`. The existing
interpreter already handled it. No logistic model code entered the
library. A genuinely new numerical operation would require additional
work. For example, the block and prepared sigmoid instructions still
use different formulas in extreme tails.

### Trace of a weighted product

These are static traces at `f7f6f82f`, before the
[shared dense update](WEIGHTED.md). They cover ordinary finite inputs on matrix-backed
designs and on a specific structured design with an intercept, one
numeric variable and a treatment-coded factor. They illustrate the
remaining maintenance issue.

| Route | How the operation reaches the numerical work |
|---|---|
| R ordinary | [Scaling and crossprod](../../r/R/algebra.R) fold a safe row multiplier on a shared design. For the factor design, [structured dispatch](../../r/R/structured.R) enters `xtx_core_struct_gram`. A matrix-backed design can fall back to base `crossprod(XA, w * XA)`. |
| Python ordinary | [Scaled design and transpose](../../python/src/XtX/_design.py) reach [crossprod](../../python/src/XtX/_algebra.py). For the factor design, `xtx_core_cross` recognizes the underlying design. Dense `from_array` goes to [selected row products](../../c/src/rows.c) via `xtx_rows_gram_sel`. |
| Both prepared | The compilers recognize the weighted Gram and call `xtx_recipe_run`. Structured tiles feed `xtx_gram_sum_rows`. Dense `numeric_tile` uses square-root scaling and SYRK for nonnegative weights, a signed update otherwise, then mirrors one triangle. |

On the factor design, ordinary and prepared paths reach the same
[structured moment accumulation and assembly](../../c/src/structured.c).
The original three dense paths differed in rounding, symmetry
and range handling. The [follow-up](WEIGHTED.md) addresses this
divergence for ordinary same-design products, blocks and prepared
functions. Exceptional inputs still have host-specific fallbacks.

### Verification

On the latest production changes at `cbb655ae`, the standard R tier
reported 27,757 checks with zero failures. Python reported 3,331
passes, 349 skips and 85 warnings. A temporary C harness exercised 44 small, wide and partial
panel cases under address and undefined behavior sanitizers. It compared
ordinary, prepared and quadratic-tile updates at one and four threads. The compiler tests and 150,000 random planner graphs ran
under address and undefined behavior sanitizers. An additional temporary
comparison during the shared builder refactor found identical plan
outputs to `d927ddf4` on 200,000 random graphs. This last check covered
planner instructions and scheduling only.

## Correctness and costs

- [Identical input comparison](compare.py) runs each ordinary function
  on a dense matrix and selects all seven nonempty output subsets from
  its prepared form. The two hosts returned 532 comparable entries at
  each of one and four threads. The largest scaled difference at `cbb655ae` was 2.37 × 10⁻¹⁵ or less.
- [The downstream comparison](fit.R) reads `XtX.fit/R/objective.R`
  (file MD5 `06dfb10b904cdbf1e0458ee3014e2c1f`). It calls the existing
  `xo_products()` and the prepared functions separately inside the same
  Newton driver. Both paths converged in six iterations and rejected
  two trials for each objective. Across 15 calls per objective the
  largest scaled difference was 3.20 × 10⁻¹⁴ for logistic and zero for
  Poisson. The downstream checkout remained unchanged. A full package
  migration remains open.
- A five-term cancelling predictor exposed a bug. Adding the Hessian
  changed the scalar sum from 81.55 to 30 by switching projection order.
  Both hosts now test that output selection preserves it. Decimal
  references check the logistic tails through ±740, including nonzero
  subnormals. A literal rounded complement still gives zero at +40.
- [The memory check](memory.sh) computes a value and a gradient with
  24,000 columns under a 3 GiB address-space cap. The unrequested
  Hessian alone would require 4.29 GiB. Both hosts passed. The test
  does not bound temporary storage for second-order requests or retries.
- [The instruction comparison](profile.py) isolates one avoidable
  performance loss found during development. Branching on each predictor's
  sign made a mixed-sign test take 2.145 ms versus 1.348 ms with the
  existing block instruction. Shifting the intercept by two shrank that
  gap to 1.417 versus 1.359 ms. A reciprocal formula on ordinary values
  with a separate extreme-tail path brought the original comparison to
  1.345 versus 1.313 ms. Those measurements predate the function
  translators. The grid above uses the current function interface.
- The diff from the branch point adds 1,394 lines and removes 167 in the
  maintained production sources and build files. This counts the C core
  once and excludes generated package copies, tests and experiment notes.
  There is no demonstrated net maintenance saving while both paths exist.

## Scope

The experiment covers one design, one predictor and one in-memory
reduction stage. It provides no result about grouped database transfers,
several predictors, generalized sparse layouts, or the older direct
algebra gate. It leaves the planner installed. The functions accepted
today form a restricted mathematical subset. A package author still
needs to check that their function, imports and source environment
meet [the documented conditions](README.md#which-functions-work).
