# Sparse quadratic forms and the 128-column rule

**Keep protection for narrow designs. The evidence for 128 as the boundary is weak.** [The C predicate](../../../../c/src/contract.c#L312) recommends row evaluation of diag(X V X′) when width p ≥ 128 and E² ≤ p, where E bounds the number of active entries per row. R also requires symmetric V for this shortcut. Every tested input met the support and symmetry conditions. Removing the width test alone would send all of them to the row kernel.

[Paired measurements](results.csv) · [Reproduction script](measure.R)

| Observations | Tables faster below 128 | Median time saved by tables below 128 | Rows faster at or above 128 |
|---:|---:|---:|---:|
| 4,096 | 17/26 | 0.08 ms | 32/40 |
| 65,536 | 21/26 | 0.88 ms | 20/40 |
| 400,000 | 21/26 | 4.77 ms | 14/40 |

These counts compare medians under automatic deduplication. They weight each design, width and requested worker count equally. The small cases rarely justify an additional branch. The tall cases show why removing this one would be costly.

## What drives the difference

Tables pay to contract the coefficient matrix with the contrasts before processing observations. Rows evaluate the active pairs at every visited observation. Cached duplicates can drastically reduce that number.

| Design at 400,000 observations | Width | Workers requested | Tables, ms | Rows, ms | Rows evaluated |
|---|---:|---:|---:|---:|---:|
| Factor with slope | 20 | 1 | 4.20 | 13.35 | 400,000 |
| Factor with slope | 126 | 1 | 4.97 | 14.03 | 400,000 |
| Factor with slope | 128 | 1 | 4.06 | 13.52 | 400,000 |
| Factor with slope | 130 | 1 | 3.96 | 13.56 | 400,000 |
| Factor with slope | 128 | 2 | 2.59 | 9.26 | 400,000 |
| Crossed factors | 128 | 1 | 9.36 | 1.17 | 128 |
| Same crossed factors, deduplication off | 128 | 1 | 8.07 | 15.41 | 400,000 |

The last two rows use the same data and V. The faster path flipped in all six paired batches. Both the slope and crossed designs have E = 4. Width and maximum support alone cannot resolve this choice. At 64 columns, crossed factors also favored rows with deduplication (0.84 versus 4.77 ms with one worker), despite the current rule choosing tables.

A rule based on n or duplicate counts would have consequences beyond timing. [The R cache](../../../../r/R/structured.R#L105) shares the recommendation across subsets of a design. Changing routes can change rounding. Before changing that contract, test first-call costs and reproducibility across subsets. These measurements offer little reason to replace 128 with another fitted constant.

## Reproduction

From this directory with the audited R package installed, run the following command. The affinity list is specific to this machine.

```sh
taskset -c 0,1,8,9 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 Rscript measure.R
```

* R 4.5.3, XtX 0.0.1.8, GCC 15.3.0 at -O2 with contraction off, OpenBLAS 0.3.33, AMD Ryzen AI 7 PRO 450. Other benchmarks ran on separate cores sharing memory bandwidth. Absolute times can vary.
* The script draws shuffled balanced treatment-coded factors, independent normal numeric columns and a symmetric positive semidefinite V. The five families use one factor, one factor with a slope, two crossed factors, and a factor plus two or nine numeric columns. Their respective support bounds are 2, 4, 4, 4 and 11. Width includes the intercept. Interaction cases use 126 and 130 as feasible neighbors of 128.
* Each comparison overrides only the cached recommendation on a local design. It checks the original C decision and verifies both public outputs against the intended kernels. The same R build executes both routes. Six alternating batches measure warmed `quadratic_diagonal()` calls including input validation, with the repetitions per batch recorded in `reps`. Setup, cache construction and verification are outside the timer. Requested threads are upper limits. The script records row-kernel visits after any deduplication.
* Across 198 default comparisons and 14 controls, the largest absolute difference between full outputs was 2.14 × 10⁻¹⁴ or less. Each route also agreed within 7.11 × 10⁻¹⁵ with a dense computation on 64 sampled observations per design.
