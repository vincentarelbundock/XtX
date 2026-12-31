# Revisit the 128-column quadratic gate

**Keep the current decision for now.** Removing the width floor alone slowed every sweep. A replacement using available grouping and the size of the symmetric matrix looks much faster here, but recomputing that choice per subset can change the same observation's answer from zero to one. The next shared C task should be numerical agreement under cancellation.

## C kernel evidence

[contract.c](../../../../c/src/contract.c#L312) currently recommends sparse rows for width p ≥ 128 and maximum active support E satisfying E² ≤ p. All 320 distinct design, height, width and worker configurations passed the support test. We used finite symmetric matrices. Safety and symmetry checks remain necessary.

The [standalone C harness](study.c) measures the real table and sparse kernels, with four routes for factor designs. At n = 400,000, p = 128 and one requested worker, medians from the first sweep in ms were

| Design | E | Distinct rows evaluated after grouping | Tables | Plain rows | Group, evaluate, expand | Reuse groups, evaluate, expand |
|---|---:|---:|---:|---:|---:|---:|
| One factor | 2 | 128 | 2.59 | 9.82 | 0.70 | 0.18 |
| Two additive factors | 3 | 4,160 | 4.41 | 21.54 | 2.28 | 0.53 |
| Two crossed factors | 4 | 128 | 5.68 | 21.14 | 1.98 | 0.25 |
| Factor + two continuous columns | 4 | 400,000 | 3.87 | 13.39 | — | — |

Below 128, fresh grouping beat tables in 50 of 52 eligible cases in the first sweep and 51 of 52 on repeat. Plain rows won only 6 of 90 and 4 of 90 below 128, respectively, across all designs. Fresh grouping for the crossed example used 1,602,616 bytes of temporary storage versus 553,416 for tables and 1,584 for plain rows. Reuse excludes the retained map. These are measured peaks of live scratch requests, excluding inputs, outputs, prebuilt row structures, allocator overhead and BLAS internals.

## Alternatives

We replayed each policy on the same paired medians. The **size rule** chooses sparse rows if a bounded factor map can be built or p² > n. The table kernel allocates a symmetric copy of V with p² doubles, while the output has n doubles. This comparison is a proxy for setup cost. It omits the number of contractions, their shapes and the amount of reuse. The case for a fresh map here requires only categorical terms and two Cartesian-grid arrays together no larger than the n-int map, as in the new extension path. All policies in the table have access to that same grouping logic whenever they choose rows.

| Sweep | Cases | Stock rule, ms | Drop 128, ms | Size rule, ms | Faster observed route per case, ms |
|---|---:|---:|---:|---:|---:|
| [First](results.csv) | 210 | 635.41 | 746.97 | 344.94 | 339.73 |
| [Repeat](repeat.csv) | 210 | 568.91 | 669.21 | 311.00 | 310.23 |
| [Additional heights and widths](wide.csv) | 80 | 840.50 | 918.22 | 576.95 | 533.66 |
| [Factor plus nine continuous columns](nine.csv) | 30 | 285.31 | 327.81 | 171.46 | 170.00 |

Each row adds one call per configuration. The last column is an optimistic lower bound from the observed pairs. The largest individual slowdown of the size rule versus stock was 0.17 ms with bounded grouping. However, at one million rows and p = 1,024 both rules chose the slower route for a factor with a slope, costing 56.19 vs 38.31 ms on one worker. The same dimensions favored plain rows for the factor plus two continuous columns (44.67 vs 58.87 ms). There is no universal crossover at p² = n.

With no grouping, the first sweep totaled 1,118 ms under stock and 529 ms under the size rule. With preexisting maps for every categorical design it totaled 589 vs 269 ms. [Policy replay](score.py) also scores unconditional tables, a factor-only decision and comparing p² to n E². These are kernel comparisons. They exclude host validation, cache lookup, descriptor construction and dispatch overhead.

## A numerical counterexample

Ordinary test matrices gave at most 1.78 × 10⁻¹⁵ absolute disagreement. All expanded grouped predictions matched plain rows exactly. A separate [cancellation case](cancellation.csv) demonstrates why a decision based on the current row count is unsafe.

Take a 20-column design with intercept, factor and two continuous columns. In the first row the intercept, first dummy and first continuous value are all 1. Set V = vvᵀ + eeᵀ where v has entries 10⁸ and −10⁸ for the intercept and dummy, zero elsewhere, and e selects the first continuous column. This positive semidefinite quadratic has exact value 1 on that row. The table route combines the continuous contribution with 10¹⁶ before cancellation and returns 0. The row route returns 1. With p² > n, dropping the **last** observation changes the answer for the **first** from 0 at n = 400 to 1 at n = 399. The existing rule consistently picks tables in this example. It already has the accuracy problem.

The [shared C contract](../../../../c/include/xtx_core.h#L631) requires subset-stable dispatch. [R memoizes the recommendation](../../../../r/R/structured.R#L105) across subsets. Caching the first shape encountered would introduce order dependence. A future implementation could preserve original design metadata through all subsets, or make the arithmetic agree before using the current shape. Neither is a one-line deletion. Retain the support test, table feasibility cap and non-symmetric safeguards in any follow-up.

## Reproduction

From this directory, with GCC and an LP64 OpenBLAS library, run

```sh
d=$(mktemp -d)
taskset -c 4,5 sh run.sh "$d" /path/to/libopenblas.so
python3 score.py "$d/results.csv" "$d/repeat.csv" "$d/wide.csv" "$d/nine.csv"
cat "$d/cancellation.csv"
```

AMD Ryzen AI 7 PRO 450, GCC at -O2 with contraction disabled, one BLAS thread, one or two requested OpenMP workers. Other experiments used separate logical CPUs, including SMT siblings, so clock speed, cache and memory contention can vary. The harness reuses prepared term and row descriptors, resets scratch after every call, warms each route and reports the median of six batches alternating forward and reverse order. Cold means constructing the map on every call. Reuse assumes a map is already present. The harness calls xtx_code_groups even outside the bounded regime for diagnostic timings, using hashing for grids larger than n. Only bounded cases count as fresh in the policy replay. Mixed designs evaluate all rows. The study covers treatment-coded factors and continuous inputs, with finite symmetric V and no fused linear prediction. It does not establish behavior for arbitrary contrasts, many-core throughput, or another BLAS.
