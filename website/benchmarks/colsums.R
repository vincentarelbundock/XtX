# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R). Sums of
# the weighted rows within the 20 levels of f2.
w <- rnorm(n)
res <- bench::mark(
    "rowsum(w * X, g)" = rowsum(w * X, big$f2),
    'design_statistic(w * DX, "sum", by = g)' = design_statistic(w * DX, "sum", by = big$f2),
    iterations = iters(10), check = close)
# xtx: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) design_statistic(w * D, "sum", by = big$f2)))
