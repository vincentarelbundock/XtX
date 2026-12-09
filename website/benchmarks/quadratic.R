# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R). The
# diagonal of X V X', as for the variances of predictions.
V <- crossprod(matrix(rnorm(ncol(X)^2), ncol(X))) / ncol(X)
base_diagonal <- function(X, V) rowSums((X %*% V) * X)
res <- bench::mark(
    "rowSums((X %*% V) * X)"    = base_diagonal(X, V),
    "quadratic_diagonal(DX, V)" = quadratic_diagonal(DX, V),
    iterations = iters(5), check = close)
# XtX: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) quadratic_diagonal(D, V), iterations = 5))
