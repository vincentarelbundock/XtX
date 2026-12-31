# Repeated rows in the structured full Gram

**Keep direct execution.** Even guaranteed duplication does not justify a new
partition on every full Gram. A large unweighted interaction benefited with
both worker counts. With four workers most large designs ran slower, and
grouping weights can change cancellation by an entire unit.

## Experiment

The [trial](rows.c) uses the existing [factor partition](../../../c/src/groups.c)
when distinct input factor code arrays have a product of level counts strictly
below the row count. This proves a repetition without sampling. Numeric terms,
adjusted codes, invalid codes or insufficient evidence of duplication keep
the ordinary path. Each call remaps the factor codes to first representatives,
sums counts or weights by pattern and runs the same structured Gram on those
representatives. This adds serial work and scratch storage for one row ID
per row, lookup tables by possible pattern, and factor codes and mass per
observed pattern. The ordinary Gram already aggregates factor moments.

Run `sh notes/query-planner/full/rows.sh > /tmp/rows.csv` from the repository
root. The script injects the experiment into an isolated R build. No production
switch or caching is involved. The [driver](rows.R) times R crossprod calls
including all preprocessing after design construction, with BLAS limited to
one thread. Each time is the median of nine randomly ordered batches of ten
calls at 4,096 rows or three calls at 100,003 rows. The patterns column is an
independent, untimed count. The runs do not measure Python host costs or
the separate sampled fallback for designs outside structured execution.

## Observations

Each cell reports median partition time divided by direct time and the number
of faster cases out of 14. The seven designs include one to three factors,
an interaction, wide factors and logical data, each with and without signed
weights. Declines are included. The continuous interaction is a separate
negative control in both files. These unpinned timings are exploratory.

| Rows | Workers requested | [Run 1](rows.csv) | [Run 2](rows-repeat.csv) |
| ---: | ---: | ---: | ---: |
| 4,096 | 1 | 1.004 (6) | 0.982 (10) |
| 4,096 | 4 | 0.906 (10) | 0.952 (11) |
| 100,003 | 1 | 0.779 (11) | 0.764 (13) |
| 100,003 | 4 | 1.231 (1) | 1.148 (2) |

For the large 512-column three-way interaction without weights, one worker
went from 1.66 to 0.67 ms and four from 0.89 to 0.59 ms in run 1. With
weights and four workers this same interaction slowed in both runs.

All ordinary comparisons passed R all.equal with tolerance 1e-10. For an
intercept and factor codes (1, 2, 1, 2), weights (1e16, -1e16, 1, 0) gave
an intercept cross-product of 1 directly and 0 grouped. Switching the middle
weights gave 0 directly and 1 grouped. Both orders have exact sum 1.
Finite inputs alone cannot guard this rewrite.

A narrower experiment worth considering is deriving marginal counts from a
joint contingency table **already needed** by an unweighted interaction.
This avoids a second partition and avoids building all joint patterns for
designs that need only small margins. Integer counts are exact in doubles
up to 2^53, though contrast arithmetic and its summation order still need
separate verification.
