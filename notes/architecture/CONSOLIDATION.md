# How much simpler is XtX?

At `b70041bd`, ordinary calls and prepared functions share the local
reducer. The old block capture, fusion scheduler and separate local
grouped sums have gone. The [source audit](audit/DELETION.md) counts
58,679 maintained production lines, down 1,605 from the 31 December
2026 main snapshot (`4f94fb5e`) and up 1,749 from the 1 January 2027
metadata baseline (`3d540ce7`). It counts C, R and Python sources and
bindings once, including embedded help and excluding synchronized copies.

## One local grouped reduction

An indicator product such as `crossprod(g, X)` or `g.T @ X`, a grouped
sum and a prepared score `Xᵀu` all ask for a transpose product within
groups. A sum uses a unit response. A separately supplied weight stays
in the dot product, while an explicitly scaled column rounds first.
The [local checks](ARITHMETIC.md#grouped-sums-and-means) recover 1
for a group containing `2^60, 1, -2^60`.

Removing `gsum.c` and its host routes in `1d3b7a22` put the decision in
[reduce.c](../../c/src/reduce.c). Since `7ac8273d`, eligible dense scores
can split by rows or whole columns. Both use the same checked arithmetic.
A [completed membership check](metadata/PROBES.md#checking-shared-group-codes)
covers further scores and retries in that call.

R also uses this reduction for `crossprod(W, X)` with sparse `W`. Each
stored weight selects a row and each column defines a group. This
removes a separate decision about which rows to expand. In both hosts,
unweighted means can recover from overflow by scaling the sum and count
together. SQL aggregation, sparse crosstabs and variance have separate
rules.

## Earlier experiment through `a6159ccc`

The measurements and checks below describe the 31 December 2026 draft
while it still included block capture. The [following round](PLANNER.md)
removed the separate recipe compiler and made the projection optional.

### What we removed

- In `b64f0636`, `gsum.c` stopped returning intermediate tables to R
  and Python. Finishing each group matrix in C removed two host calls
  and their checks. The intermediate table remained as scratch.
- In `e008f943`, the executor in `tiles.c` lost its
  `prepared` switch. The same row program gets the same projection order,
  range checks and recovery behavior whichever front end produced it.
  The hosts still control what happens on a failed calculation.
- In `b2e890f1`, the executor stopped decoding the compiler's triples
  into a second array of instructions with embedded data pointers.
  A call binds the live inputs separately. Both hosts can pass mutable
  programs, so the core still copies and checks the active triples before
  starting workers. This is one instruction format, with no permanent
  native program handle. Such a handle would need ownership and
  serialization rules of its own.

A captured reciprocal sigmoid and a stable sigmoid remain distinct
operations. At −740 the reciprocal can round to zero. Python code taking
the log of that result with divide-by-zero errors enabled must still
raise. The stable sigmoid preserves a representable negative tail for
prepared likelihoods. The R and Python tests exercise those contracts.

### A bug exposed by sharing execution

For one column with entries 2^319, 2^320, 2^320 and signed weights
2^−332, −2^−334, 2^−600, the Gram contributions are 2^306, −2^306,
2^40. With fixed ranges the retry grouped the last two together and lost
the residual. The compiled product returned zero.

In `a6159ccc` the retry measures the magnitudes for the score and the
Gram separately. It uses a common power of two for as many terms as fit,
so these three contributions now give exactly 2^40. The usual path still
takes one pass. The rare retry can now take five passes in total, including
measurement. Both suites also check the smallest subnormal through 2^332
at one and four threads. Very wide ranges can require separate sums, so
adversarial cancellation can still lose precision. These are floating-point
reductions.

### Size

Counting maintained C, R, Python, bindings and build changes once, this
round since `b9789929` added 225 lines and removed 243. Across the whole
draft from `bcdb4323` (30 December 2026) the counts are 1,732 and 369,
a net increase of 1,363 lines. Generated copies of the core, tests and
evidence are excluded.
The numerical fix consumed most of this round's reduction in lines.
The major remaining costs are two host translators and the existing
block capture and planning code.

## Measurements of the early draft

These are medians in milliseconds on one shared machine. We ran one
timed process at a time. Small differences can change sign on repetition.

### Complete dense logistic fits

The [draft rerun](dense-latest.tsv) uses `a6159ccc` and the
[main measurements](fit-comparison.tsv) use the previous separate
installation of `4f94fb5e`. The main timings are reused. Each method
has eight measured fits of 20,000 rows and 128 columns. Setup, solving,
rejected trials and convergence are included.

| Host | Threads | Main block | Draft block | Draft ordinary | Draft prepared | Plain matrix main / draft |
|---|---:|---:|---:|---:|---:|---:|
| R | 1 | 128.86 | 144.55 | 123.20 | 92.06 | 156.09 / 180.69 |
| R | 4 | 83.44 | 74.70 | 62.86 | 52.36 | 90.19 / 114.51 |
| Python | 1 | 75.18 | 86.60 | 72.09 | 62.37 | 89.64 / 90.45 |
| Python | 4 | 47.28 | 40.55 | 37.08 | 31.99 | 38.90 / 37.72 |

Prepared fits were fastest in these comparisons. The draft's existing
block was slower than main's at one thread in both hosts. R's plain
matrix controls also varied substantially across processes. The
[earlier comparison](COMPARISON.md) explains the different objectives in
the two languages and the unusually slow ordinary Python path on main.
Every R fit took seven steps, every Python fit five. All rejected three
trials. Coefficients differed from dense references by less than 5 × 10⁻¹⁷.

### Factors

In the [warm step comparison](factor-latest.tsv), all 16 prepared-to-block
ratios passed the proposed limit of 1.25. Both methods use the draft
build. Each step includes projection, logistic arithmetic, score and
weighted Gram. We used one or two factors, R and Python, and one and four
threads. The ratios were 0.514–0.966 for 200,000 rows (61 repetitions)
and 0.945–1.030 for five million (17 repetitions). The maximum scaled
error against ordinary factor algebra was below 2.4 × 10⁻¹⁴. The reference
uses the Gram of the square-root-scaled design to avoid materializing
all indicator columns. It shares the design decoder with both methods.

The [matched R fits](matched-latest.tsv) start from the same existing
design and use four threads, weights, offsets and the same objective.
The downstream block uses `xo_products()`. Each of 17 pairs alternates
which method runs first. Coefficients agreed exactly in every pair.

| Rows | Block total | Prepared total | Block setup | Prepared setup | Median paired difference, prepared minus block | Prepared wins |
|---|---:|---:|---:|---:|---:|---:|
| 200,000 | 41.57 | 23.97 | 0.41 | 3.33 | −18.65 | 16/17 |
| 5,000,000 | 458.39 | 486.91 | 24.64 | 43.63 | −8.40 | 10/17 |

The five-million-row case is inconclusive. Subtracting setup within each
fit gives median execution times of 430.44 ms for the block and 404.92 ms
prepared. The medians of the two totals and the median within-pair
difference answer different questions. A few costly prepared fits moved
the two summaries in opposite directions. In the previous experiment
prepared won only 4 of 17 pairs. Ownership remains material.

### Grouped sums

[Grouped timings](grouped.tsv) compare `846d319e` with `e008f943`.
The simulated design has 200,000 rows, a numeric regressor, 100 factor
levels and 2,000 groups. We alternated plain and signed sums for 16
rounds after warming up. Group coding and dense checks are outside the
timer. The largest absolute discrepancy was below 1.8 × 10⁻¹⁵.

| Host | Threads | Plain before → after | Signed before → after |
|---|---:|---:|---:|
| R | 1 | 1.077 → 1.058 | 1.208 → 1.220 |
| R | 4 | 0.920 → 0.964 | 1.101 → 1.071 |
| Python | 1 | 0.617 → 0.639 | 0.666 → 0.693 |
| Python | 4 | 0.849 → 0.726 | 0.906 → 0.912 |

The simplification gives no consistent speedup. The benefit is that the
core owns the entire operation and both bindings have less to maintain.

## Checks and reproduction for the early draft

The standard R tier returned 27,912 checks with zero failures. Python
reported 3,355 passes, 349 skips and 85 warnings. Cross-language comparisons
covered 532 entries per thread count, with maximum scaled discrepancy
below 2.4 × 10⁻¹⁵. Logistic and Poisson optimization traces kept their
iteration and rejection counts, with maximum scaled differences below
3.2 × 10⁻¹⁴. The memory limit check, compiler checks, 150,000 random
planner graphs and a local 44-case sanitizer check of dense panels passed.

Use the [same fit and factor commands](COMPARISON.md#reproduction) with
the draft installed at `a6159ccc`. For the grouped comparison install each
revision separately, set `BUILD` to that revision and run
`Rscript notes/architecture/grouped.R` and
`python/.venv/bin/python notes/architecture/grouped.py` from this checkout
inside the thread loop. Keep the thread limits and core dump setting
from those instructions.

## What changed afterwards

The early draft allowed one predictor, one design and three reductions.
Prepared functions now accept multiple designs and predictors, selected
outputs and grouped second stages, including on DuckDB. Later measurements
cover [ownership and rebinding](metadata/OWNERSHIP.md) and
[complete fits](metadata/FITS.md). Each report identifies its own builds.
