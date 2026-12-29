# Stable logistic derivatives in the generic graph

[stable.R](stable.R) evaluates one weighted logistic objective at a fixed coefficient vector. There are 500,000 rows, ten numeric predictors, an intercept, prior weights and offsets. The graph computes the loss and gradient together and can optionally add the Hessian.

| Requested outputs | Ordinary graph | Tiled graph | Previous built-in loss |
|---|---:|---:|---:|
| Loss and gradient | 27 ms | 13 ms | 9 ms |
| Loss, gradient and Hessian | 39 ms | 20 ms | 16 ms |

These are medians over nine rounds on one thread. The script alternates methods in randomized order, with a separate R session for the previous XtX build. Each method uses the same simulated data. Timings include graph construction. Preparing the old design and binding its response happen before timing. Every output is checked against a dense calculation at tolerance 1e-10. This measures one evaluation. A complete fit also includes the solver, convergence decisions and inference.

The new graph reuses `exp(-abs(eta))` for all three quantities. At large positive predictors, computing the small tail directly preserves derivatives that would disappear in `1 - plogis(eta)`. A first-order request skips the entire Hessian, including its allocation. Both graph modes use the same R expressions.

To reproduce the graph comparison, run the following from the repository root with the updated package installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript notes/optimization-study/tiles/stable.R
```

To include the third column of timings, append the path to an R library containing the earlier build with `row_kernel()`. The historical [IRLS update timings](results.md) use different expressions and omit the objective.
