# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R).
w <- rnorm(n)
bench::mark(
    "crossprod(X, w)"  = crossprod(X, w),
    "crossprod(DX, w)" = crossprod(DX, w),
    iterations = iters(10), check = close)
