# In-memory QR centering without random prototypes

Kata 6m11 and nmrv. The two decisions shared the same cause. When the term expansion failed, R and Python tried to infer a change of coordinates from two synthetic model matrices. With replacement, even balanced factors can miss a level, and separate level coverage cannot guarantee a full-rank interaction. See the [prior coverage experiment](../../optimization-audit/followup/qr/README.md). A larger random sample still cannot prove the identity. The width ceiling prevented a large temporary allocation while arbitrarily turning off the opportunity for wider designs.

**Decision.** Derive the transformation from the stored terms or decline centering. Both the sample size and the width ceiling disappear from in-memory QR. The existing C prototype-size function remains reachable by the remote path only. The separate systematic sample R uses to estimate an appropriate mean above 100,000 rows is unchanged. No change to the condition-number triggers, rank tolerance or pivoting policy.

## What C can establish

When removing a shifted scalar leaves a matching earlier term, its columns can already be subtracted directly. The principal missing case was a factor-specific slope with a different contrast basis. The slope after shifting by μ needs the old slope minus μ times its contrast function of the factor. In an indicator basis the coefficient on the intercept is the function's value at the omitted level. The coefficient on each indicator is the difference from that value. C now constructs these coefficients at unit shift and verifies the resulting equality at **every declared level**, including unobserved levels. The same rule works for dense indicator encodings, omitted levels other than the first, and repeated indices if the function is constant on those indices. A later substitution can reuse that expansion in an interaction.

A missing lower-order term, a non-indicator change of lower basis, or an unsupported higher-order change of basis can cause the transform to decline. The existing QR path then works from the unshifted Gram and, when required by its existing error checks, additional passes over the data. An otherwise valid transformation can also be rejected when the retained columns depend on dropped columns. A direct match of identical dense contrasts continues to work.

This removes a probabilistic optimization, including its occasional successes on unsupported bases. For example, with sum contrasts for the main effect and full dummy slopes, R now declines the change of basis. In the 12 sum-contrast cases below the largest new scaled coefficient discrepancy was 1.41e−11. This does not guarantee equivalent rounding for other ill-conditioned designs. In a separate exploratory three-level sum-contrast case with offset 1,000, disabling centering changed the maximum absolute difference in absolute R-factor entries versus dense QR from about 3e−11 to 3e−8. The existing factor-correction trigger is higher than the centering trigger. No threshold was adjusted to compensate.

## Full fits

Each cell sums per-case median times in milliseconds for five fresh QR factorizations plus one coefficient solve each. Builds ran in both orders, displayed first / reverse. Matrix construction, correctness checks and reference QR are outside the timer. The host was shared and the R clock has millisecond resolution. Use the direction and scale, especially for the smaller cases. The workers column is the requested XtX count, with BLAS limited to one thread.

| Language | Workers | 1,200 rows old | New | 32,768 rows old | New |
|---|---:|---:|---:|---:|---:|
| R | 1 | 121 / 388 | 47 / 139 | 37 / 115 | 24 / 44 |
| R | 4 | 108 / 384 | 46 / 125 | 32 / 87 | 17 / 37 |
| Python | 1 | 66.5 / 164.4 | 17.8 / 48.0 | 47.5 / 96.5 | 18.1 / 40.8 |
| Python | 4 | 64.7 / 164.8 | 19.7 / 49.4 | 48.4 / 84.5 | 17.1 / 71.3 |

The 1,200-row designs have 49, 50 or 51 columns, spanning the old sample minimum. They include factor slopes, balanced levels, a single observation at one level, an unused level, integer and Boolean terms, a near dependency, an exact alias, offsets up to 1e6 and row permutations. R additionally covers changed sum contrasts. The 32,768-row case has 128 columns and two row orders. All 88 R and 76 Python configurations had the reference rank and retained pivot order in both builds and passes. Neither fit nor solve emitted warnings. R compared against base QR including full pivot order. Python used the independent retained pivot indices from R and NumPy Householder QR on those columns, avoiding a different rank rule. Maximum coefficient errors scaled by 1 + absolute reference were unchanged at 3.60e−6 in R and 2.28e−5 in Python. Maximum absolute residual discrepancies were unchanged at 1.69e−8 and 3.99e−8 respectively. All four maxima arose at the largest offset. Per-process high-water marks are cumulative across cases.

## Isolated transform and memory pressure

Each row ran in its own process. The two languages ran concurrently. Timings cover in-memory centering alone, before the shifted Gram or QR. All candidate transforms had zero error on the checked rows. Baselines returned no transform except for Python at 2,000 columns.

| Columns | Rows | Workers | R old → new, ms | R peak MiB | Python old → new, ms | Python peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1,999 | 48 | 1 | 8,537 → 199 | 831 → 282 | 3,670 → 12 | 520 → 181 |
| 2,000 | 6,000 | 4 | 9,744 → 254 | 832 → 282 | 33,450 → 7 | 772 → 181 |
| 2,001 | 48 | 1 | 12 → 202 | 252 → 282 | 1.9 → 10 | 181 → 181 |
| 2,400 | 7,200 | 4 | 215 → 408 | 265 → 309 | 3.1 → 10 | 194 → 195 |

The old two m × p double arrays alone cost 16mp bytes. At p = 2,000 and m = 8,000 this is 256,000,000 bytes before the factorization, workspace, copies, product check and shifted unit prototype. A streamed second matrix would leave the random support problem and the first matrix intact. The new change-of-basis loop allocates no scratch, so it requires neither a new size calculation nor a storage cutoff. The existing transform requires the host-allocated p × p doubles and p × number-of-shifts integers. Python overwrites the unit transform, R retains it for the setup and allocates the shifted transform separately. The shifted variables also need row data. In a Linux Python process given 96 MiB of additional address space after design construction, the old transform raised MemoryError and the new one succeeded. At 16 MiB both failed because the output itself needs over 30 MiB.

**Wider successful shifts can increase full-fit memory.** In addition to host objects, the core requests the p × p transformation buffer even on a declined attempt. Success enables a further p × p shifted Gram, retained shifted factors, and potentially additional host data. The complete QR still needs quadratic space. The old width ceiling never limited the direct term-expansion path. The full-fit measurements below include all live allocations via process high-water RSS.

## Boundary fits

These are complete Python QR and coefficient solves on a factor with six rows per level, a within-level slope at 1024 ± 1 and an independent Boolean term for odd widths. Integer coefficients and exact fitted responses provide a direct check. Every fit had full rank, identity pivot, no warnings and maximum residual at most 2.28e−13. One run per process at four requested workers, subject to host load.

| Width | Seconds old → new | Peak MiB old → new | Max coefficient error old → new |
|---:|---:|---:|---:|
| 1,999 | 19.97 → 2.48 | 640 → 484 | 1.89e−10 → 2.27e−13 |
| 2,000 | 50.49 → 1.48 | 862 → 484 | 2.27e−13 → 2.27e−13 |
| 2,001 | 12.00 → 3.16 | 348 → 483 | 2.11e−10 → 5.82e−11 |
| 2,400 | 14.66 → 2.49 | 378 → 598 | 2.62e−10 → 2.27e−13 |

## Replay

Use the repository root, R and the project Python environment on Linux. The scripts rebuild the earlier revision with just the QR changes in a disposable directory. The fit and transform scripts write their CSVs in this notes folder. The exploratory contrast script compares centering enabled and disabled on the earlier revision. Its columns are level count, contrast, offset, then for each setting the centering flag, scaled coefficient error, absolute fitted-value error and absolute difference of absolute R-factor entries.

```sh
set -eu
d=notes/query-planner/qr-shift
work=$(mktemp -d)
sh "$d/build.sh" "$work"
sh "$d/fits.sh" "$work/old" "$work/new"
sh "$d/run.sh" "$work/old" "$work/new"
sh "$d/boundary.sh" "$work/old" "$work/new" > "$d/boundary.csv"
sh "$d/pressure.sh" "$work/old" "$work/new" > "$d/pressure.csv"
R_LIBS="$work/old/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript "$d/contrast.R"
```

The isolated candidate also passed the two R test files `test_qr_center.R` and `test_qr.R` (164 and 889 checks) and Python `test_qr.py` (83 tests).
