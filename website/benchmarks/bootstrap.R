# One bootstrap replicate of the least squares coefficients, on the model with
# factors of setup.R: resampling the rows of the prebuilt dense matrix, the
# same resample as counts used as weights on the dense matrix, and the counts
# as weights on the design matrix. The three give the same coefficients.
y <- big$y
idx <- sample(n, n, replace = TRUE)
w <- tabulate(idx, n)
bench::mark(
    "Base R, resampled rows" = {
        Xi <- X[idx, , drop = FALSE]
        solve(crossprod(Xi), crossprod(Xi, y[idx]))
    },
    "Base R, counts as weights" = solve(crossprod(X, w * X), crossprod(X, w * y)),
    "xtx, counts as weights" = solve(crossprod(DX, w * DX), crossprod(DX, w * y)),
    iterations = iters(10), check = close)
