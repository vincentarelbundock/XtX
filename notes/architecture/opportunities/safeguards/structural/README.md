# Counting implicit ones in mapped reductions

**Prototype a count path selected outside the row loop.** The simple guard in this probe saved time on all unweighted fixtures, but slowed the weighted crossed-factor control. Keep this out of production pending a full comparison.

## Coverage and proof

At `4f8a233b`, `c/src/reduce.c` already folds structural unit multipliers, skips structural zeros, shares some moments, and can copy indicator squares from intercept products. In `accumulate_rows`, an explicit one or a scalar weight equal to one reaches `column_product` as a null weight. When both numeric operands are also absent, the mapped reducer still sends each unit through the compensated accumulator via `add_cell` or `xtx_dot_block`.

For this narrow case, increment only `sum` for a surviving bucket, or add the panel length for an ungrouped intercept. Keep the existing 24-byte accumulator, validation, map decoding, group omissions, sign reconstruction, merging and replay. Guard on the **entire** row count `by.n <= 2^53`. Each observation contributes at most once per bucket per moment. Shared moments skip duplicate updates. A cell starts at zero and only receives unit contributions, so its partial sums and every panel count are exactly representable integers. TwoSum residuals, low sums and risk stay zero. Signs are applied later. The guard must apply to a whole homogeneous moment, never a numeric operand that happens to equal one in some rows.

The result does not generalize directly to weights, slopes, rounded scales or arbitrary integer-valued responses. For proven integer responses one could separately use a bound on the sum of absolute values, with an overflow-safe test. A final total below 2^53 alone cannot establish that earlier partial sums fit.

## Measurement

Run `taskset -c 2 bash count.sh` from this directory inside a Git checkout with the pinned revision. The script extracts two copies of the real inner kernel, changing just the unit updates in one. GCC 15.2, x86-64, one pinned CPU. The probe uses 200,000 predecoded rows, 2,048-row panels, 100 and 30 levels, and eight groups. Each run alternates call order, warms once and measures 15 calls per variant. Times below are medians of the three run medians in microseconds. The range uses the three paired ratios of checked to experimental time.

| Input | Checked µs | Count path µs | Speedup range |
|---|---:|---:|---:|
| Intercept alone | 52.31 | 0.77 | 57–69× |
| Factor | 215.10 | 135.85 | 1.58–1.62× |
| Two crossed factors | 212.44 | 175.27 | 1.21–1.25× |
| Grouped factor, omitted rows | 212.84 | 168.01 | 1.26–1.27× |
| Factor omitting reference | 229.49 | 186.00 | 1.21–1.24× |
| Weighted factor control | 250.78 | 197.92 | 1.22–1.27× |
| Weighted cross control | 213.13 | 230.28 | 0.93–0.94× |

Every paired accumulator matched byte for byte. The probe checks unweighted totals and a synthetic fallback just beyond 2^53. Weighted inputs never use the shortcut. Their changed timings show sensitivity to compiler code generation from a branch in the hot loop. A practical implementation should specialize once per moment, measure weighted controls again, and compare both language wrappers on complete workloads. These timings exclude validation, decoding, setup, initialization, scatter and merging. The intercept ratio in particular reflects eliminating a loop over predecoded units, with less than one microsecond left in the measured section.
