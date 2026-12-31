# Trying the new API in XtX.fit

[XtX.fit.patch](XtX.fit.patch) targets XtX.fit commit
`d7e92076eb842dc1e9afae4abbee243edde63099`. It passed `git apply --check`
against that checkout. Use an XtX installation exporting both
`design_compile()` and `design_prepare()`. The current version number
0.0.1.8 alone cannot distinguish that build. Set the minimum dependency
when a release containing the exports has a version number.

## Reproduce the checks

Run from the root of XtX with R, GNU patch, checkmate, DBI, DuckDB and
the candidate XtX installation available. By default [verify.R](verify.R)
reads the sibling XtX.fit checkout. Set `XTX_FIT_SOURCE` for a different
source directory. It applies the patch with zero fuzz to a disposable
copy under this directory and loads the candidate R definitions into a
separate environment. It removes the copy on exit. No downstream
installation or checkout change is needed.

```sh
R_LIBS="$PWD/.arch/lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    Rscript --vanilla notes/architecture/downstream/verify.R
```

To apply the patch later, run `git apply /path/to/XtX.fit.patch` from
the XtX.fit checkout.

## What moves

| XtX.fit location before patch | Change |
| --- | --- |
| R/objective.R, xo_products, line 100 | Move the branching block into four ordinary functions. Select the function before compilation. The step returns loss and gradient, with the Hessian only when requested. Recompute a final predictor only when requested. |
| R/optim.R, xo_problem, line 50 | Bind once for direct Newton, L-BFGS and FISTA. Keep penalty terms and line search in the solver. |
| R/reduce.R, lines 71, 112 and 166 | Compile once per fit. Bind once for resident data, once per transient batch and again when compression replaces the source with a pattern table. |
| R/gaussian_reduce.R, lines 20 and 35 | Compile projection-free weighted moments for batches. Issue the three unweighted SQL reductions directly, keeping arbitrary response expressions on the database. Preserve QR replay for ill-conditioned or near-exact fits. |
| R/reduce.R line 139 and R/optim_smooth.R line 115 | Use `crossprod(D, D * h)` on matrices and designs. |
| inst/tinytest/test_reduce.R line 25 and test_joint_products.R line 87 | Update the weighted reference and exercise both output selections through a bound step. |

These are all three runtime blocks and both explicit weighted
`crossprod()` calls under R/. The other diagonal calls in methods.R
and optim_prox.R, matrix-free operators, custom objectives, formula
fitting and remote column expressions retain their existing APIs.
The README now includes a grouped score example and a second-stage
clustered product using `by` and `then`. The package and optimizer help,
notes/benchmark-plans.R and notes/benchmark-row-kernel.R also move to
public compiled or prepared functions. Historical timings describe
the old implementations.

## Small numerical checks

For 120 rows with a numeric predictor and a three-level factor, prior
weights including zeros and nonzero offsets, the largest absolute
differences observed using the candidate compiler were as follows.

| Comparison | Maximum absolute difference |
| --- | ---: |
| Loss, gradient and Hessian against eager row derivatives and dense products, Gaussian, logistic, Poisson and Huber | 2.85e-14 |
| Coefficients against glm.fit, Newton and reducer | 7.28e-9 |
| Coefficients including L-BFGS and FISTA | 2.71e-8 |
| Final objective against the loss at glm.fit coefficients | 1.43e-14 |
| Compressed versus resident Poisson coefficients | 5.56e-17 |
| Three-batch Gaussian against lm.wfit coefficients | 8.33e-17 |
| Three-batch versus resident Poisson coefficients | 0 |
| DuckDB Gaussian against lm.fit coefficients | 1.25e-16 |

The rerun after removing capture used ordinary queries for the DuckDB fit.
Its largest coefficient difference remained below 1.25e-16.
All 12 resident solver fits converged. The script separately checks the
logistic tails at ±40, a zero-weight row at 1000 and rejection of an
overflowing Poisson start. The figures above are rounded up.

## Remaining tradeoffs

* Eager derivatives remain necessary for matrix-free methods and for
  rare layouts or numeric ranges the executor declines. This duplicates
  four formulas. The product checks compare them directly. The patch
  recognizes expected executor failures by message prefix. Dedicated
  condition classes would make this less brittle. Other errors propagate.
* Fixed inputs include full-length unit weights, a zero offset and an
  activity mask when applicable. They simplify compilation at a memory
  cost. The Huber cutoff is repeated per row. Streamed batches pay the
  binding cost again. No speed, peak memory or query-count claims follow
  from the small checks.
* This exercises the R solvers without installing XtX.fit. It does not
  cover its native helpers, the full downstream suite, historical
  benchmarks, the entire formula interface or all reader and SQL paths.
