# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R).
beta <- rnorm(ncol(X))
bench::mark(
    "X %*% beta"  = X %*% beta,
    "DX %*% beta" = DX %*% beta,
    iterations = iters(10), check = close)
