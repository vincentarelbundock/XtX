# R graph tiling for IRLS products

**Historical run.** The tables retain the prepared `row_kernel()` comparison measured before that interface was removed. The current script runs the two graph modes and the optional fastglm comparison. It skips the historical loss implementation.

[bench.R](bench.R) measures the weighted normal equations for **one update** on 500,000 rows. The two graph paths evaluate the same `design_fuse()` block. The script switches `xtx.graph_tiles` off and on, then verifies the execution path with `design_explain(..., analyze = TRUE)`. These are median elapsed milliseconds over seven randomized rounds.

| Model | Ordinary graph | Tiled graph | Former native loss | Ordinary / tiled |
|---|---:|---:|---:|---:|
| Logistic, ten numeric predictors | 40 | 24 | 28 | 1.67× |
| Poisson, ten numeric predictors | 33 | 23 | 23 | 1.43× |
| Logistic, factor interaction | 22 | 17 | 18 | 1.29× |

The numeric designs have 11 columns including the intercept. The factor design uses `~ x1 * g + x2` with 50 levels and 101 columns. The starting coefficients are all 0.05. Each call includes construction and execution of the graph. The native loss uses an already prepared design and a bound response. Its right-hand side is the Hessian times the starting coefficients minus the gradient. Input generation, design construction, solving the system and inference are outside these intervals.

An independent calculation builds the model matrix in 8,192-row blocks and computes the right-hand side from `w * eta + y - mu`. Across all models and methods the largest absolute difference in either product was below 1.6e-9. The cases use moderate predictors, canonical links, unit prior weights and no offsets.

## One-step memory

Each entry gives **cumulative R allocation / peak additional R vector heap** in MiB. Each measurement uses a separate fork after warmup. `Rprofmem()` includes allocations that were later freed. The peak is the increase in vector cells reported by `gc()` above the live baseline. These numbers exclude native allocations and cannot establish process peak RSS.

| Model | Ordinary graph | Tiled graph | Former native loss |
|---|---:|---:|---:|
| Logistic, ten numeric predictors | 30.929 / 30.967 | 0.507 / 0.542 | 0.006 / 0.013 |
| Poisson, ten numeric predictors | 23.299 / 23.332 | 0.507 / 0.538 | 0.006 / 0.013 |
| Logistic, factor interaction | 31.295 / 31.330 | 0.404 / 0.438 | 0.357 / 0.364 |

The ordinary graphs allocated eight, six and eight objects sized like a full vector of 500,000 doubles, respectively. The tiled graph and prepared loss allocated zero objects in this size range. The graph reads the integer responses produced by `rbinom()` and `rpois()` directly. A separate check with preconverted double responses gave tiled allocations of 0.51, 0.51, 0.40 MiB.

## Replaying updates and fitting a model

The optional second experiment calls fastglm with the same XtX design, a Cholesky solver, tolerance 1e-10 and covariance at the estimate. Each replay takes its number of iterations from that completed fit, solves each update with Cholesky, and returns only coefficients. The row-kernel replay includes preparing the design and binding the loss once. All coefficients agree with fastglm within 3.1e-14 in these examples.

| Model | Iterations | Ordinary replay ms | Tiled replay ms | Former native replay ms | fastglm fit ms |
|---|---:|---:|---:|---:|---:|
| Logistic, ten numeric predictors | 3 | 143 | 81 | 86 | 221 |
| Poisson, ten numeric predictors | 4 | 129 | 89 | 78 | 233 |
| Logistic, factor interaction | 4 | 119 | 64 | 68 | 197 |

**Only fastglm performs a complete fit.** The replays omit convergence checks, deviance, step control, inference and assembly of the fit object. These timings cannot establish a speedup over fastglm for full fits.

## Running the current comparison

The run used R 4.5.3, XtX 0.0.1.8 with graph tiles, the [fastglm XtX branch](https://github.com/vincentarelbundock/fastglm/commit/af8b2cc69a0dae721f9761a98025d17825ea1739) at version 0.1.6, Linux and an AMD Ryzen AI 7 PRO 450. One CPU was pinned, one thread was used, and other jobs shared the host. The script performs a warmup and calls `gc()` before each timed invocation. It prints individual timings, memory and maximum absolute errors. Small timing differences may reflect scheduling noise.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 5 Rscript --vanilla notes/optimization-study/tiles/bench.R 500000 7 TRUE
```

Omit `taskset -c 5` if unavailable. Use `FALSE` as the last argument for the one-step experiment alone, without fastglm.
