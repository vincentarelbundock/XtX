# Comparing Gram representations in the shared C planner

The revised [planner](../../../../../c/src/cells.c) compares repeated product work. For n rows, k active term entries and q basis columns, it stops grouping at floor(2nk / (2k + q²)) distinct cells. This omits the old one-time charge for reading factor codes. The limit stays below n. A failed search can now cost more, and a successful search can retain more memory than rows.

Eligible additive designs still face the existing conservative pair-grid feasibility check. When cells fit, the sparse triangle must also save more than n coefficient visits per application relative to the estimated cell work. This reserves a single row scan as a lower bound on extra preparation. It remains a heuristic. A weight update can take many passes over the rows and the planner has no forecast of the number of updates or multiplies. A second check compares pair indices, maps, block descriptors and values with the cell index, map, tags and moments. It excludes common arrays and optional cell solver metadata. The comparison bounds retained representation size against the feasible cell alternative. Temporary allocations can coexist while choosing a plan.

No new fitted timing constants, user options or plan formats were added. The operator's compact status, cell count, rounding and preconditioner can change.

## Repeat measurements

[Measured loops](repeated.csv) use 120,000 rows, one worker and fixed input seeds. Each time includes planning, building with the default block solver and 100 products. The two times per version are separate medians of three loops, in old, new, new, old order.

| Design | Before, ms | After, ms | Retained plan and numbers, MiB |
|---|---:|---:|---:|
| Additive factors | 160.9 / 162.2 | 9.9 / 9.5 | 2.31 → 1.32 |
| Additive with numeric predictors | 161.5 / 162.2 | 8.1 / 8.1 | 5.29 → 0.99 |
| Four factors | 61.1 / 61.0 | 5.0 / 5.0 | 1.33 → 0.017 |
| Crossed factors | 630.0 / 624.8 | 234.2 / 236.5 | 1.83 → 4.12 |

**Limitations.** With four factors, ten weight builds with just one product each rose from 17.9–18.0 to 29.5–29.6 ms. For three large factors both versions chose pairs, but the longer joint search raised the 100-product loop from 6.7–6.8 to 8.8 ms. Small grids, correlated factors and the smaller slope design retained cells. The checks for ten weight vectors used the independent row action as reference. Maximum discrepancy divided by max(1, maximum reference magnitude) was below 2e−14.

## Iterative solves

A [separate test](solve.R) uses five other 36,000-row designs, positive weights, ridge 1, and one or four requested workers. Each of five timed repetitions includes building the operator from a fresh plan, preconditioned conjugate gradients and a final residual check. Compare [before](old-solve.csv) and [after](new-solve.csv). Among the six runs that switched to pairs, all six were faster. The varying slope case took nine iterations instead of eight, with one-worker time falling from 3.89 to 1.70 ms. Convergence depends on the data. Both versions met the residual criterion throughout. These local timings do not establish portability.

## Reproduction

In a disposable copy, reverse [the planner change](change.patch) with `patch -R -p1 < notes/optimization-audit/followup/planner/adoption/change.patch` at the root. The resulting shared core should match [the study hashes](../../core.sha256). Build each revision with synchronized C copies into separate R libraries. From the repository root run `sh notes/optimization-audit/followup/planner/adoption/replay.sh "$OLD" "$NEW" "$OUT"`. Adjust CPU masks to the host. The four repeated CSV outputs correspond to the final four time columns of repeated.csv, matched by design, build count and applications. The [original route study](../README.md) uses the earlier revision.
