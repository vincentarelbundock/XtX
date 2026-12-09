# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R). Sums of
# the weighted rows within the 20 levels of f2.
w <- rnorm(n)
bench::mark(
    "rowsum(w * X, g)"     = rowsum(w * X, big$f2),
    "group_sums(w * DX, g)" = group_sums(w * DX, big$f2),
    iterations = iters(10), check = close)
