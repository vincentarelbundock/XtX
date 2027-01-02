# QR skip assessment

**Retain the conditional screen.** It saves a cubic search on wide, full-rank additive designs where a large condition estimate triggers a search but every column is easy. Two triangular traversals take quadratic work and one additional vector. Model order matters. Reversing the two factors without an intercept in the example below already avoids that search in the previous version.

## Results

The [controlled comparison](qr.tsv) passes identical Grams through the Python native QR interface for 37 cases. Timings exclude constructing the Gram and solving. Balanced examples use analytical counts. The only numerical QR change in the C source was the screen for certain full-rank unpivoted local fits after the shift decision. QR was 3.41, 4.22 and 4.58 times faster on balanced 20 × 256, 20 × 384 and 20 × 512 additive factors, respectively. The seven-factor balanced case was 4.43 times faster. The reversed 384 × 20 case was 3% slower despite never reaching the screen. Several sparse and randomly crossed examples also skipped it in both builds. Interpret small timing differences cautiously.

Every case returned matching status, rank and callbacks. For successful cases the pivot, factor, returned Gram, retained shifted factor when present and a solve using the retained factor matched bit for bit. Controls include empty and aliased columns, nested factors, shift and remote decisions, extreme scaling, missing or infinite Gram entries, and nearly collinear columns spanning the rank cutoff.

The [whole-fit check](qr-fit.tsv) includes direct block construction, QR including Gram construction, and the coefficient solve. At 7,680 rows and 403 columns the 20 × 384 case took 9.31 ms before and 2.70 ms after. An appended near-duplicate with a relative perturbation of 2⁻¹⁰ still required the search, taking 6.89 and 6.90 ms. All eight Grams, pivots, ranks, factors and coefficient vectors agreed exactly. The largest score residual, max |Xᵀ(y − Xb)| divided by ‖X‖F ‖y‖₂, was below 2 × 10⁻¹⁷.

## What the comparisons establish

The [gate probe](qr-gate.tsv) calls both C routines directly with identical inputs, using NumPy Cholesky factors of positive-definite test Grams. Of 291 small cases, the screen accepted 204. None of those led to a nonzero sequential result. All 68 nonzero sequential results triggered refusal. The remaining 19 refusals illustrate conservatism. In the controlled table, screen and hard are separate diagnostic calls on NumPy Cholesky factors for full-rank unshifted local cases with an immediate shift request. A value of −1 means no separate probe. These diagnostics do not instrument the timed library.

The argument depends on a successful conventional Cholesky, binary64 arithmetic, gradual underflow, accurate normalization, and ordinary dot-product rounding bounds. The estimate bounds the inverse of the normalized triangular factor through the row and column sums of a nonnegative triangular solve. The comparison needs the rounding allowance for two distinct factorizations. The eigenvalue test alone on the original Cholesky would not justify skipping the normalized sequential search. No evidence here extends the guarantee to fast-math builds or arbitrary vendor precision. The small checks cannot prove the guarantee or estimate deployment-wide benefit.

## Reproduction

Use a parent directory containing compiled Python packages under `before/python/src` (65af0524) and `after/python/src` (candidate), plus this folder as `review`. Set `QR_ENV` to a shell file selecting the Python executable and adding dependency site-packages to `PYTHONPATH` for `python -S`. Avoid paths to any other XtX extension. The scripts check which module actually loads.

```sh
QR_ENV=$XTX_ENV bash review/qr.sh
QR_ENV=$XTX_ENV bash review/qr_fit.sh
```

Each script uses CPU 3, one BLAS and one OpenMP thread, in before/after/after/before order. Each process times three calls following one check. Tables give the pooled six-call medians per build and the ratios in both process orders. A ratio above one favors the candidate. Runs cover one Linux machine, with no claims for R, multithreaded QR or other platforms.
