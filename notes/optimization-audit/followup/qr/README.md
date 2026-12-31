# QR batching and centering

Keep bounded batches and a limit on prototype storage. The main opportunity is to eliminate the prototype solve where the terms already determine the centering transform. Neither 32 nor 2,000 is a mathematical crossover. These are experiments on the in-memory shared C implementation. No production changes.

## Why 32 columns

[`products` and `residuals`](../../../../c/src/chol.c#L618) pass blocks of right-hand sides to a host. A product forms XW with n rows, then Xᵀ(XW). BLAS tiles inside a multiplication cannot bound the XW matrix returned to the host. For b suspects the C residual routine itself uses 3pb + p scratch doubles plus small stack arrays. Its norm callback may receive **2b** columns when every suspect has zero Gram diagonal and the original norms need checking. Thus one host matrix can cost 16nb bytes. At one million rows and b = 32 this is 512 MB. Peak process memory can be higher.

Removing the cap also changes work. [The recheck loop](../../../../c/src/chol.c#L725) can stop as soon as a batch establishes that some suspect is independent. In [the measurements](batch.csv) with 96 nearly dependent columns, 32-wide batches check 32 suspects before the expensive fallback, then use three calls to recover all 96 hard columns. With a single batch, the initial recheck processes all 96 as well. In contrast, 96 exact aliases require all suspects to be checked whatever the batch size.

### Controlled C callback experiment

[batch.R](batch.R) calls the shared C factorization via R with the same cached Gram and deterministic dense callbacks. Timings include the C factorization and the product and norm callbacks, excluding initial Gram formation and the reference QR. The 16 base columns are Gaussian. Additional columns are exact aliases, nearly dependent copies with independent Gaussian noise of scale 1e−5, a repeating mixture with scales 0, 1e−9 and 1e−5, or all zeros. The zero case (`under`) forces the uncertain-zero path via the smallest-value callback. It exercises that memory path without simulating true underflow. The batch size of 512 fits every tested case in one batch.

Each cell of timings gives pass 1 / pass 2 in ms. Each pass uses one warmup and the median of three trials per case, with build order reversed on pass 2. The sum counts each of the 22 cases once. The last column is the size of the largest single XW temporary on this grid.

| Batch | Sum of medians | 32,768 rows, 96 aliases | 32,768 rows, 96 near | Max MiB |
|---:|---:|---:|---:|---:|
| 8 | 614.4 / 671.1 | 132.4 / 142.3 | 132.0 / 121.2 | 2.0 |
| 32 | 335.2 / 382.4 | 75.6 / 73.8 | 64.2 / 79.8 | 8.0 |
| 128 | 408.3 / 423.1 | 69.2 / 68.8 | 111.6 / 121.2 | 24.0 |
| 512 | 407.8 / 392.2 | 59.2 / 58.1 | 104.3 / 110.3 | 24.0 |

All variants agreed with R's direct QR on rank and retained pivot order at tolerance 1e−7. The maximum relative discrepancy in the absolute retained R diagonal was 9.07e−10. These checks do not guarantee identical rounding or rank at a tolerance tie. In particular, convergence and retry decisions in [`settled`](../../../../c/src/chol.c#L170) apply to a batch.

**Recommendation.** Keep batching. A future alternative could ask the host how much space it has for XW, or stream blocks of XW into the second multiplication. A cap based on host memory alone would still miss early termination. Avoid tuning 32 to the winner on a single BLAS implementation.

## Why 2,000 columns

[`xtx_center_rows`](../../../../c/src/chol.c#L66) returns max(200, 4p) through p = 2,000 and zero above. This is an eligibility gate for a structured design's random prototype. Dense designs with a known shift can bypass it. The cost of the two m × p double matrices at p = 2,000 is 256 MB before QR, copies, checks and the p × p transformation. Prototype QR work grows cubically once m = 4p. Dropping the gate would allow 6.4 GB just for the two matrices at p = 10,000. An independent issue is that [`shift`](../../../../c/src/chol.c#L754) requests the two p × p buffers T and Gs before the host confirms it can shift. Delaying the Gs allocation until the first callback succeeds saves one p × p allocation on an unsuccessful attempt, about 32 MB at p = 2,001. A failed attempt still needs T with the current callback API.

### Coverage can fail long before the cap

Both [R](../../../../r/R/qr.R#L274) and [Python](../../../../python/src/XtX/_qr.py#L104) draw factor codes uniformly with replacement, build prototypes with and without the numeric shift, and require the first prototype to have full rank. For a factor with L levels and one continuous x, the additive model needs every level at least once. The fully interacted model needs every level at least twice to estimate a level-specific intercept and slope. With independent continuous draws and m ≥ p these conditions suffice almost surely in exact arithmetic. The expected count of deficient levels is L times the probability that a Binomial(m, 1/L) count is below that minimum.

| Width | Additive full coverage out of 1,000 | Interacted full coverage out of 1,000 |
|---:|---:|---:|
| 32 | 967 | 1,000 |
| 64 | 341 | 912 |
| 128 | 119 | 830 |
| 256 | 11 | 674 |
| 512 | 1 | 456 |
| 1,024 | 0 | 213 |
| 2,000 | 0 | 43 |

[Simulation](prototype.csv) used the C sample sizes and 1,000 random prototypes per case. This models combinatorial eligibility. The solve itself can fail additional checks. Even doubling to 8p at width 2,000 gave coverage in only 517 of 1,000 additive cases, with 512 MB of prototype matrices. A failed prototype leaves the QR algorithm free to proceed without shifting.

[Actual uncached calls](observed.csv) to the R in-memory centering routine confirmed the effect. For additive designs at widths 32, 64, 128 and 256, transforms were obtained in 31, 11, 4 and 0 of 32 trials respectively. The **original data had exactly four observations per level**. Every successful transform agreed with the analytic one within 1e−8 entrywise. The analytic transform gave X T = X_shifted exactly in all eight test designs.

### Accuracy at the boundary

[Boundary cases](boundary.csv) call the shared C QR routine using the known Gram of an 8,192-row matrix with orthogonal Walsh columns including the intercept. The second column is 4,096 plus 0.99 times a balanced sign column. The callback supplies an analytically known transformation and shifted Gram if eligible. This isolates the gate from the random prototype and from Gram summation. At widths 1,999, 2,000 and 2,001, all ranks and pivot orders were correct. Without shifting, the second diagonal of R had relative error 1.09e−9. With the analytic shift the error rounded to zero. The gate switched off that improvement at 2,001. This constructed example probes conditioning. The [additional passes](../../../../c/src/chol.c#L817) on harder problems were not needed here.

**Recommendation.** Keep memory protection. Prefer a general transform from term membership and contrast bases, expanding products of shifted variables and verifying that every lower-order term lies in the earlier columns. The existing [closed-form routine](../../../../c/src/chol.c#L112) still needs coefficients K learned through a prototype. Validate any structural replacement against missing lower-order terms, differing contrasts, scaled designs, rank-deficient inputs and extreme shifts. A balanced sample for each factor separately cannot guarantee coverage of interactions.

## Reproduce

From the repository root, use a fresh temporary directory and the R package dependencies plus microbenchmark. The scripts build isolated copies, varying only the batch macro. CPU masks 12 and 13 here refer to separate cores. Change them to available cores on another machine. The local runs used R 4.5.3, GCC 15.3, one OpenMP and BLAS thread and shared host load. Timing differences between nearly identical cases can reflect system noise.

```sh
root=$PWD
d=$(mktemp -d)
cp notes/optimization-audit/followup/qr/*.R notes/optimization-audit/followup/qr/*.sh "$d"
cd "$d"
taskset -c 12,13 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 sh build.sh "$root"
sh run.sh
```
