# Dense weighted panels

The baseline is the two-panel tile loop. The new loop packs one panel,
applies the predictor and row kernel, accumulates gradients and any
optional outputs, then scales that same panel by the square roots of the
curvatures. BLAS SYRK updates one triangle. The final reduction mirrors
it once. For signed tiles, GEMV accumulates one triangle using the
predictor buffer for a weighted column. This avoids splitting sums of
opposite sign into two potentially large subtotals.

Prepared plans reuse scratch across native calls. Each worker has its
own slice. Custom R callbacks get private storage so a nested evaluation
can safely use the same plan. Scratch stays live with the plan, and is
excluded from serialization. There is no new tuning parameter.

## Repeated calls

Use the same [script](benchmark.R) with each XtX build. Results are
[before](before.csv) and [after](after.csv). Each job warms the plan,
profiles R allocations over ten calls, then times fifteen repetitions
on 100,000 rows. Allocations exclude retained scratch and external BLAS
memory. They do not measure peak process memory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 Rscript benchmark.R results.csv
```

| Columns | Operation | Before ms | After ms | Before bytes/call | After bytes/call |
|---:|---|---:|---:|---:|---:|
| 30 | Logit value and gradient | 2.96 | 3.15 | 532616 | 8288 |
| 30 | Logit including information | 8.26 | 7.48 | 546984 | 22784 |
| 30 | Weighted Gram | 6.42 | 5.31 | 546696 | 22496 |
| 30 | Signed Gram | 6.31 | 5.36 | 546696 | 22496 |
| 100 | Logit value and gradient | 6.61 | 6.87 | 550680 | 26768 |
| 100 | Logit including information | 43.01 | 31.80 | 709832 | 186864 |
| 100 | Weighted Gram | 39.61 | 28.85 | 708984 | 186016 |
| 100 | Signed Gram | 45.28 | 44.45 | 708984 | 186016 |

Gradient-only calls were slightly slower here. Signed weights had mixed
timings across runs, especially at 100 columns. Expect the main gain when
computing information with nonnegative curvature.

## Matched full fits

These are the first four cases of the sibling XtX.fit script
`notes/benchmark-reducer.R`, using the same unchanged xtx.fit build.
Run with one thread, a prebuilt design, seven repetitions and
fastglm 0.1.6. Both use Cholesky IRLS with zero starts, matched stopping
and covariance at the previous iterate. Each timed call includes vcov.
The fastglm column is from the comparison with the new build.

| Family | Rows | Columns | Iterations | Before ms | After ms | fastglm ms |
|---|---:|---:|---:|---:|---:|---:|
| Logit, focused | 10000 | 100 | 5 | 23.72 | 18.22 | 31.17 |
| Logit | 50000 | 30 | 4 | 19.57 | 18.05 | 28.14 |
| Logit | 100000 | 30 | 4 | 39.33 | 36.67 | 57.06 |
| Poisson | 100000 | 30 | 5 | 43.60 | 39.56 | 68.73 |

The fits matched iteration counts and passed deviance checks. Maximum
absolute differences from fastglm were below 5e-16 for coefficients
and 1.1e-19 for covariance. Timings reflect one machine and BLAS build.
