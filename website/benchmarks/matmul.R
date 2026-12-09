# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R). xtx is
# also timed on its first call on a fresh design (first_call(), setup.R).
beta <- rnorm(ncol(X))
res <- bench::mark(
    "X %*% beta"  = X %*% beta,
    "DX %*% beta" = DX %*% beta,
    iterations = iters(10), check = close)
# xtx: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) D %*% beta))
