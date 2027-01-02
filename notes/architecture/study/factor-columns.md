# Grouped variance and transpose products with factors

The [paired experiment](results/factor-columns-paired.tsv) compares the XtX sources at `3c79060f` and `b191643f`. Each cell gives the earlier time followed by the new time in **median milliseconds per call**. Both versions start with a pre-built design.

## What changed

- **Variance and standard deviation.** For a factor column the groups need only the multiplicities of zero and one. For a varying slope the active rows supply their actual values. The [row engine](../../../c/src/tiles.c) feeds those values and the implicit zero counts to the [same two-pass calculation](../../../c/src/groups.c) used by a dense matrix. Each term needs space for its group and column combinations plus a bounded row buffer. Previously both bindings expanded all columns in panels. Weights, scaled combinations and general contrasts still work through those panels. See the [numerical checks](../audit/NUMERICS.md#compressed-group-variances) for limits and rounding.
- **Transpose products.** The core already decoded the factor indices once per tile for all responses. The expensive part was accumulating the ordinary numeric columns next to the factors. They now use the same compensated dot product as dense scores on supported machines. A trial with a serial pair of accumulators took 37.7 ms for eight responses on the million-row mixed design in R at one thread. Reusing the existing vectorized loop took 24.6 ms in that trial. The table below reports a separate paired run.
- **Small calls.** In R, structured products can read a plain design directly. The code constructs the combination object only when needed. The vector coefficient check now handles missing and infinite inputs in the same call. Python can borrow an ordinary float64 array without converting it. Array subclasses, including masked arrays, retain their conversion rules. An explicit thread setting is validated once and capped again against the current process limit, including after a fork.

## At 100,000 rows and 128 columns

The mixed formula is `~ x + b + f` and the interaction formula is `~ x * f`. The group statistics use 64 groups. Joint products compute a weighted Gram and a transpose product together. The logistic fit includes the Newton iterations.

| Design | Operation | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---|---:|---:|---:|---:|
| Mixed | Group variances | 90.4 → 2.01 | 60.6 → 2.02 | 60.2 → 1.65 | 21.3 → 1.64 |
| Interaction | Group variances | 93.7 → 1.89 | 63.6 → 1.91 | 69.2 → 1.50 | 23.3 → 1.57 |
| Mixed | Eight responses | 3.87 → 2.17 | 1.96 → 1.02 | 3.98 → 2.27 | 1.92 → 1.33 |
| Interaction | Eight responses | 3.41 → 2.65 | 1.68 → 1.07 | 3.93 → 2.89 | 1.88 → 1.54 |
| Mixed | Joint products | 1.80 → 1.59 | 0.476 → 0.417 | 1.75 → 1.51 | 0.448 → 0.377 |
| Interaction | Joint products | 1.91 → 1.81 | 0.647 → 0.618 | 1.91 → 1.69 | 0.624 → 0.571 |
| Mixed | Logistic fit | 15.1 → 14.0 | 10.3 → 10.4 | 9.39 → 8.41 | 4.19 → 3.92 |
| Interaction | Logistic fit | 15.2 → 14.4 | 9.87 → 9.44 | 10.1 → 9.37 | 4.92 → 4.67 |

The large variance gains come from doing less work per factor. Four threads add little to this calculation because the factor counts and active rows are read serially. Continuous variance changed very little. In the same paired experiment the four-thread weighted Gram alone took longer in R, from 0.448 to 0.539 ms on the mixed design and from 0.630 to 0.814 ms with interactions.

A [separate four-thread R repeat](results/gram-recheck.tsv) held the batch size fixed at 16 calls. With A for previous and B for new, process order was BAAB then ABBA. Each process timed 17 batches. Across 68 batches per version the mixed design went from 0.526 to 0.528 ms and the interaction design from 0.868 to 0.883 ms. The smaller gaps in this repeat and variation across processes make it hard to establish the size of any slowdown.

## At one million rows and 16 columns

| Eight responses | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---:|---:|---:|---:|
| Mixed | 42.2 → 25.1 | 13.8 → 9.30 | 44.6 → 27.3 | 17.2 → 13.0 |
| Interaction | 39.7 → 31.3 | 12.0 → 10.0 | 45.5 → 35.2 | 18.0 → 15.1 |

## At 2,048 rows and 16 columns

On the mixed design at one thread, a single transpose product fell from 50.0 to 34.1 µs in R and 13.2 to 8.12 µs in Python. For continuous columns a single prediction fell from 47.5 to 36.6 µs in R and from 10.5 to 9.72 µs in Python. The continuous R transpose product stayed at 42.3 µs.

## Compared with base R and NumPy

In the independent [Performance grid](../../../website/explorer/results.csv), XtX won all 48 pre-built factor and interaction variance comparisons (24 against base R, 24 against NumPy) and 44 of 48 including construction. On the same layouts with eight responses, XtX won 34 of 64 pre-built comparisons and 58 of 64 including construction. These counts pool both thread budgets and give equal weight to each win regardless of the margin.

## Method

For each size, design, language and thread budget, we ran four fresh processes in order, previous, new, new, previous. Each process timed 13 batches at 2,048 rows and five elsewhere using the [profile harness](../../../website/benchmarks/profile/README.md). We pooled both processes per version. The file includes 3,680 XtX batches plus 30 base R reference rows for checking the results. The largest scaled difference from pre-built base R was below 3.68 × 10⁻¹³. The Performance page uses an independent run with both matrix preparation settings and matched baseline thread budgets. Small differences can change direction between runs.
