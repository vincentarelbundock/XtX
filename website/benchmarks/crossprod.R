# On prebuilt matrices (setup.R): X, the dense model matrix, and DX, the
# design matrix. Building them is not timed (see construction.R).
bench::mark(
    "crossprod(X)"  = crossprod(X),
    "crossprod(DX)" = crossprod(DX),
    iterations = iters(10), check = close)
