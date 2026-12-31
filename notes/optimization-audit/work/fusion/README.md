# Shared Gram and response products

The planner can now request XᵀWX and XᵀWY together even if p² exceeds n or the response width r exceeds p. The earlier [experiment](../../next/fusion/README.md) still enumerated a triangle of response terms. Here the response matrix is one term and only contributes columns. Its pair with itself is absent from both planning and assembly. The id array contains only the pairs outside BLAS. For q dense design columns, the packed output holds q(q + r) doubles per worker. The unweighted diagonal tile uses SYRK on its square and GEMM on any remaining response columns. The weighted path uses GEMM. The same driver and assembler handle ordinary Grams, rectangular products and these pairs.

The [hosts](hosts.md) allocate p² + pr output doubles and preserve shape and names. This removes extraction of XᵀWX from the augmented square. Multiple responses may still require concatenation and slicing. When the caller explicitly asks for YᵀWY, the planner can still attach it to an augmented step under both original storage conditions. Otherwise that product executes separately. Multiple explicitly requested squares may still incur unused cross-products.

## Memory and fallback

The planner stops adding operands when their concatenation would exceed the existing 256 MiB reduction allowance. It counts repeated graph operands conservatively. The kernel separately charges the response panel, a second panel for weighting, at most one moment per level and numeric product, and the main sparse moment records, indices and keys. It lowers the worker ceiling or declines before writing either result if even one worker would exceed that allowance. The estimate excludes other memory such as existing design work, secondary totals, host conversions and output allocations. A decline preserves the original expression order. This is a memory policy and can exclude profitable fusions.

[Allocation probes](final-memory.csv) compared with the [earlier builds](memory.csv) show cumulative R allocations after warmup. At 4,096 × 64 with four responses, 200,368 bytes fell to 148,824. At 4,096 × 8 with 512 responses, the original planner ran separate products and used 8,585,080 bytes. The new route used 8,784,568. Eliminating the square avoids quadratic growth with r, but the packed panel can cost more than separate evaluation. These totals exclude native BLAS internals and do not measure peak RSS.

## Measurements

The [paired run](paired.csv) and [final replay](final.csv) alternate two installed R builds on the same inputs. Five timed calls follow warmup and comparison with separate evaluation. Each row below sums per-case medians in milliseconds across continuous, indicator and mixed integer, continuous, logical and factor designs, with and without weights. Cases cover 1,024–65,536 rows, widths 8–512, 1–128 response columns and one or four requested workers. The comparison build predates this pass. The replay includes the final compact moment ids and the additional metadata charge.

| Cases | Earlier pair, before → after | Final replay, before → after | Final wins |
|---|---:|---:|---:|
| Previously eligible, 84 | 284.7 → 252.4 | 338.2 → 276.7 | 56 |
| p² > n, 36 | 151.8 → 125.2 | 155.6 → 126.1 | 34 |
| r > p, 36 | 303.7 → 147.9 | 401.1 → 173.1 | 34 |
| All 156 | 740.2 → 525.6 | 894.9 → 575.9 | 124 |

The largest loss on replay was 3.62 ms for a weighted numeric 65,536 × 64 design with eight responses and one worker. Errors divided by max(1, largest absolute reference entry) were at most 7.12e−15. Cases carry equal weight. This is one machine with background activity. The earlier whole-build sweeps in old.csv, new.csv and their repeats show large drift. Use the paired comparisons for interpretation. CPU affinity allowed two physical cores with their hardware threads, so the four-worker times do not measure four-core scaling.

## Reproduction

Install the two R builds as described in the [overview](../README.md). From here, run the following with CPU affinity adjusted for the host. The input seed is fixed. Each paired run waits until both processes are warm before timing them sequentially.

```sh
taskset -c 6,7,14,15 python3 paired.py "$OLD_LIB" "$NEW_LIB" > replay.csv
R_LIBS="$NEW_LIB" OPENBLAS_NUM_THREADS=1 Rscript memory.R final
R_LIBS="$NEW_LIB" OPENBLAS_NUM_THREADS=1 Rscript interrupt.R
Rscript score.R
```

The scoring script reads the archived CSVs. The timer test relies on R elapsed-time polling. The permanent [R tests](../../../../r/inst/tinytest/test_graph_moments.R) include 513 dense columns, a partial row block and a factor-only design with zero dense columns. Both run with and without signed weights.
