# Complete estimator checks

Run from the repository root after installing this branch in the indicated
R library and Python environment. Both scripts require DuckDB. Python also
uses pandas, NumPy, SciPy and formulaic. Each script sets XtX and DuckDB to
one thread and prints a success line for each backend. Any mismatch stops
the script.

```sh
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export R_LIBS="$PWD/.arch/lib"
Rscript --vanilla notes/architecture/validation/estimators.R &&
    python/.venv/bin/python notes/architecture/validation/estimators.py
```

## What these add

[The R tests](../../../r/inst/tinytest/test_prepared.R) and
[the Python tests](../../../python/tests/test_prepared.py) cover individual
reductions, output selection, rebinding, extreme logistic tails, grouped
products and a finite-difference check on a small Gaussian example.
[fit.R](../fit.R) also exercises iterative fits and comparison with
downstream objective code. Here the same ordinary estimators run to
completion in both languages on 181 deterministic rows, in memory and on
DuckDB. Each backend is compared with independent dense calculations.
The fixture has three factor levels, an intercept, numeric predictors
and uneven clusters with negative and positive keys.

| Calculation | Independent check |
| --- | --- |
| Gaussian ridge | Reuse the Gram and right-hand side at three penalty strengths. Compare with augmented QR in R and an SVD pseudoinverse in Python. The intercept is free. |
| Penalised cubic spline with a factor | Apply second differences to the five spline coefficients. Compare estimates and effective degrees of freedom with the augmented fit and the trace of its projection on the observation rows. |
| Logistic ridge and unpenalised Poisson | Run Newton to a score below `1e-9`. Compare coefficients and objective with dense BFGS and test the dense score at the prepared solution. Curvature changes at each step. |
| Gaussian location and log standard deviation | Fit both predictors jointly. At zero, positive and negative residuals give a signed 4 by 2 mixed block. Compare the full score and Hessian with central differences of the normal log density, then compare the fitted parameters and objective with dense BFGS. |
| OLS diagnostics | Compare leverage with the dense projection diagonal, HC1 with observation influences, grouped scores with explicit sums, and uncorrected one-way and two-way cluster covariance with grouped influences. Check sorted group keys and restore SQL observation order by ID. |

The default bound is `2e-9 * (1 + abs(reference))` per entry. Independent
optimizers can stop at slightly different coefficients. The coefficient
bounds use `1e-7` for the GLMs and `2e-6` for the joint Gaussian. Central
differences use step `1e-4`, with bounds `2e-6` for the score and `1e-5`
for the Hessian. R uses a tight BFGS stopping threshold because the
strongest logistic penalty exposed early stopping in the reference.

## Boundaries

- Prepared code computes reductions. The host runs the solver, adds
  penalties, computes degrees of freedom and assembles covariance matrices.
  Leverage uses ordinary `quadratic_diagonal` with the prepared inverse
  Gram as input. Returning a leverage vector from a prepared reduction
  is outside this interface.
- The spline uses stored truncated cubic columns. Neither SQL spline
  construction nor a compact spline representation is exercised.
- Each grouped evaluation uses one key. Two-way clustering uses separate
  evaluations for each key and their stored intersection, with inclusion
  and exclusion in the host. No small-sample cluster correction is applied.
- The remote tests use one DuckDB source with complete rows. They do not
  establish support for joins between designs, other SQL dialects,
  rank-deficient fits or arbitrary expressions as remote row inputs.

These are deterministic correctness checks. They make no timing or memory
claims.
