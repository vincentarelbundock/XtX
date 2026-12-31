# Sparse quadratic dispatch after compacting shared factor tables

The new table layout avoids impossible factor combinations. The width gate still sends many expensive mixed designs to rows. A simple structural alternative looks promising on ordinary mapped contrasts but loses on repeated numeric slopes in R and on wide explicit contrasts in both hosts. Keep the existing gate pending a change to those algorithms. The data provide no particular justification for 128.

## Experiment

[The R harness](dispatch.R) and [Python harness](dispatch.py) time the complete internal `quadratic_diagonal(D, V)` operation after construction and warmup, including validation, fallback and output expansion. This helper has become private. These timings do not measure `design_fuse` capture, streaming or a user-visible speedup. Each case times the current cached recommendation and both forced choices in random order for five batches. Batches average four calls at 4,096 rows and one at 200,000. The forced table route matched the direct structured result exactly. Across both builds the maximum absolute difference between rows and tables was below 1.8e-14. This difference matters for exact equality tests.

Each mapped sweep covers widths 64, 128 and 512 (one additional column for overlap), one and two requested workers, two row counts and six families. The explicit control uses one worker and width 512 or 513. The positive semidefinite V is symmetric and dense. We used CPUs 12 and 13, one BLAS worker, and two OpenMP workers. Baseline and candidate ran sequentially under variable shared load. Compare policies within each run. Differences between builds include noise and unrelated changes.

| Build and host | Cases | Stock timed | Stock replay | Tables | Rows | Rows for factors only | Rows for grouped inputs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline R](before-r.csv) | 72 | 230.21 | 238.55 | 134.89 | 274.94 | 121.07 | 110.28 |
| [Compact R](after-r.csv) | 72 | 190.33 | 193.87 | 115.40 | 233.69 | 105.43 | 97.18 |
| [Baseline Python](before-py.csv) | 72 | 156.65 | 157.49 | 62.04 | 195.73 | 56.57 | 56.57 |
| [Compact Python](after-py.csv) | 72 | 150.76 | 151.16 | 55.19 | 190.00 | 50.30 | 50.30 |
| [Explicit R on candidate](explicit-r.csv) | 12 | 43.86 | 43.68 | 62.43 | 43.68 | 51.87 | 46.67 |
| [Explicit Python on candidate](explicit-py.csv) | 12 | 44.59 | 44.92 | 66.68 | 44.92 | 54.65 | 54.65 |

Each value sums case medians in milliseconds. Stock timed independently repeats the host call with its original cached recommendation. Replay selects the forced measurement for the same recommendation. Every design in the sweep satisfies the support test, so removing just the width condition gives the Rows column. The last two policies have no fitted cutoff. Factors only chooses rows for purely categorical designs. Grouped inputs chooses rows where R reports fewer visits, and assumes the pure categorical family qualifies in Python. Python visits are left blank because the C binding does not expose them. This policy is optimistic because the selection itself pays no search cost.

## Why the mixed cases matter

One worker, 200,000 rows, mapped contrasts on the candidate, times in milliseconds.

| Formula | Width | R visits on row path | R tables | R rows | Python tables | Python rows |
|---|---:|---:|---:|---:|---:|---:|
| f * x, continuous x | 128 | 200,000 | 5.96 | 13.35 | 1.54 | 6.88 |
| f * x, repeated ±1 x | 128 | 128 | 3.72 | 1.41 | 1.71 | 6.29 |
| f + x | 128 | 200,000 | 2.70 | 7.67 | 1.05 | 3.77 |
| f + g + x | 128 | 200,000 | 3.50 | 11.70 | 1.64 | 5.96 |
| f * g | 128 | 128 | 3.76 | 0.97 | 1.79 | 0.34 |
| f * g + x | 513 | 200,000 | 3.35 | 9.73 | 2.28 | 8.67 |

R groups repeated numeric slopes on the row path. Python's C binding calls `xtx_factor_groups` for eligible pure factor inputs and skips mixed numeric slopes. Shared factor levels influence table setup while shared complete rows influence repeated arithmetic. They are different properties.

An explicit treatment matrix for the overlapping 4,096 × 513 Python case took 6.62 ms with tables and 0.54 ms with rows. At 200,000 × 512, the explicit R additive case took 7.05 ms versus 5.70 ms. Dense contrast contractions can be costly even when every level selects at most one coefficient. Choosing different arithmetic based only on how the same contrast is stored risks failing exact parity across explicit and implicit contrasts.

## Recommendation

Investigate canonicalizing exact indicator matrices to the same indexed gathers for prediction. Then apply a proven row partition to *the same* table computation when available, including expansion. That avoids changing arithmetic with cache state or subsets. Check explicit contrasts, repeated numeric slopes, cold partition construction and joint prediction outputs before replacing the width test. Neither a fitted width adjustment nor an unconditional switch meets these conditions today.

## Replay

Run each build in its own installed R and Python environment from this directory, with the matching package tests on the Python path. Baseline used the pre-compaction workspace snapshot and candidate used the compact mapped pair implementation. The optional explicit controls were run only on the candidate.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="../../../../python/tests:${PYTHONPATH:-}"
taskset -c 12,13 Rscript dispatch.R after-r.csv
taskset -c 12,13 python dispatch.py after-py.csv
EXPLICIT=1 taskset -c 12,13 Rscript dispatch.R explicit-r.csv
EXPLICIT=1 taskset -c 12,13 python dispatch.py explicit-py.csv
python summarize.py
~~~
