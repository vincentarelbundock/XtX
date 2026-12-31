# Generalizing the in-memory design_fuse planner

See the [regression checks](guard/README.md), [algebra roadmap](algebra-roadmap.md) and [solver investigation](solvers.md) for the follow-up work.

**Recommendation.** Let the existing graph planner describe a shared pass with any number of outputs. Start with numeric designs where several operations need the same rows. Keep the existing efficient Gram and response product, and keep quadratic forms on their current numerical path. The factor experiment shows why a universal row loop would be a mistake.

This directory contains a working [C experiment](executor.c), an [adapter to the real R graph](bridge.R), a [production design](design.md) and [methods and replay instructions](methods.md). The original experiments used a disposable build based on bcdb4323. The [production implementation and timings](production.md) cover the subsequent shared C planner and its R and Python bindings.

## The idea

Imagine asking for fitted values, a residual score, the residual sum of squares and the weighted sums of squared columns. The first two columns in the diagram are shared.

```text
                              ┌─ return fitted values
D panel ───► fitted values ───┤
   │                          └─► residual ──┬─► square and sum
   │                                         └─► multiply by w ─┐
   ├───────────────────────────────────────────────────────────►┴─► score
   └────────► square columns, weight and sum ────────────────────► diagonal
```

A worker can return the fitted values and use them immediately. The residual, weighted residual and squared residual need only a small block of storage each. Asking for another result adds another consumer of those values. It need not require a special kernel for every combination.

The existing planner supports some of this already. Its row program has fixed slots and declines when a temporary must also be returned or read elsewhere. In the [test expression](cases.R) that writes out the fitted value repeatedly, the recorder produced twelve live nodes. The prototype lowered them to nine instructions including inputs and emitted just one projection. Explicitly naming the fitted value reduces the advantage but does not eliminate the opportunity to stream the residual.

## What the comparisons show

The first test asked whether sharing works within the same execution engine. Across 180 larger cases, one compressed panel beat separate passes through that engine in **179**. It also beat the one-row interpreter in **176**. Yet the [first complete graph test](graph.csv) using compressed panels everywhere took 2,114 ms in total versus 1,955 ms for the package. The explanation is that the package already has faster ways to perform many individual operations. Eliminating repeated scans can still lose if the shared pass gives up BLAS or structured factor arithmetic.

The second implementation keeps the same instructions and uses BLAS on packed numeric columns when possible. These are end-to-end results against the existing design_fuse implementation, including graph capture and output shaping. Times sum per-case median milliseconds. Each column compares the same single-worker controls with one of two parallel sweeps.

| Larger workloads | Cases | Stock → prototype | Second comparison | Wins in each comparison |
|---|---:|---:|---:|---:|
| Ordinary Gram and response | 30 | 105 → 156 | 120 → 165 | 8 / 11 |
| Column sums, two scores, weighted diagonal, grouped sums | 30 | 355 → 200 | 370 → 202 | 22 / 23 |
| Fitted values, residual score, squared error, weighted diagonal | 30 | 358 → 194 | 372 → 206 | 28 / 28 |
| Prediction, quadratic, score, sums and diagonal | 30 | 516 → 238 | 540 → 233 | 15 / 18 |
| Weighted Gram, scores, fit, diagonal and grouped sums | 30 | 545 → 267 | 635 → 275 | 20 / 22 |
| Two weighted Grams, weighted scores and sums | 30 | 282 → 259 | 301 → 267 | 13 / 14 |
| **All** | **180** | **2,161 → 1,315** | **2,340 → 1,347** | **106 / 116** |

Expensive integer cases dominate the total. The median case took 10–14% less time. Numeric-only and integer-only designs were the strongest candidates. Factor interactions won just 9 and 11 of 36 cases. For a 300,001 × 26 interaction, the existing normal-equation pair took 5.78 ms and the one-pass row proposal took 16.62 ms.

**The promising subset.** Excluding the existing normal-equation pair and numerically sensitive quadratics, the numeric and integer subset won 48 of 48 larger cases in both comparisons. Median elapsed time fell about 53%. This subset was identified after inspecting the results. It is not a proposed list of hard-coded patterns.

**New workloads.** A [separate test](holdout.R) varied shapes from 8,191 × 4 to 32,771 × 96 and 131,073 × 17, used up to eight workers, and combined new requests. The prototype won 53 of 60 in each comparison, including all 12 grouped cases. Median time fell 43% and 51%. Six of seven losses in each comparison were on the smallest shape. The largest loss there was 3.35 ms. The single-worker controls are shared between comparisons. Large timing outliers in the uncapped runs are retained and explained in [methods](methods.md).

## Which gains require a new executor?

* **Prepare integer inputs once.** The [20 controls](controls.csv) took 367 ms with the original integer design, 180 ms when an equivalent double design was already available, 140 ms with the prototype on integers and 102 ms with the prototype on doubles. Reusing a converted design explains a substantial part of the gain. The remaining difference warrants further work. The comparison changes representation and excludes setup in the preconverted case.
* **Combine simple response columns first.** Four scores took 46.4 ms summed over four integer configurations. Explicitly combining them in the existing multi-response kernel took 14.4 ms including assembly and extraction, compared with 15.0 ms using the shared executor. A single kernel call with multiple inputs is already an effective plan for those cases.
* **Share intermediate values even when returned.** In the [stress study](stress.csv), spelling out the projection repeatedly cost 181 ms versus 83 ms. With explicit assignment it cost 91 ms versus 76 ms. The latter comparison won only six of ten. Cumulative R allocations for the assigned expression fell from 323 MB to 138 MB across those calls. Some workloads allocated more, including a one-worker numeric four-score case at 40 KB versus 1.03 MB.
* **Respect the solve boundary.** In [20 regression fits](fit.csv), the driver used the existing paired kernel, solved for the coefficients, then used shared residual processing. It won all eight numeric and integer cases and only three of twelve factor-containing cases. The driver supplied the two stages explicitly. Some integer fits were very noisy.
* **Protect numerical decisions.** A [positive semidefinite example](checks.R) with exact first value 1 produced 0 on the current table path, 1 on the compressed row path and 0 when the quadratic stayed separate. The result should not depend on which unrelated output accompanied it. The ordinary timing cases passed numerical comparisons, but these routes are not generally interchangeable.

## Decision

Implement a shared preparation lifetime and multi-output row expressions in the current planner. Prefer an existing single kernel whenever it already computes exactly the requested outputs. Extend numeric panels to multiple consumers and let them emit values used by later operations. For factor designs, investigate sharing cell codes and numeric products within the structured kernels. Do not replace them wholesale with sparse row enumeration. No additional fitted thresholds are justified by this evidence.

[Proposed integration and safeguards](design.md) · [Benchmark methods](methods.md) · [Controlled comparison script](summarize.R) · [Replay](replay.sh)
