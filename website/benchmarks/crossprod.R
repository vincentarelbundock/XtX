# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R). XtX is
# also timed on its first call on a fresh design (first_call(), setup.R).
res <- bench::mark(
    "crossprod(X)"  = crossprod(X),
    "crossprod(DX)" = crossprod(DX),
    iterations = iters(10), check = close)
# XtX: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) crossprod(D)))
