if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))

    ## Signed sums, repeated columns and rows, and a non-indicator contrast.
    d <- data.frame(x = c(1, -2, 3, -1, 0, 4), f = factor(c("b", "a", "c", "b", "c", "a")))
    contrast <- list(f = "contr.sum")
    D <- design_matrix(~ x * f, d, contrasts.arg = contrast)
    M <- model.matrix(~ x * f, d, contrasts.arg = contrast)
    w <- c(-2, 3, 0, 1, -1, 4)
    i <- c(6L, 4L, 3L, 6L, 2L, 1L)
    j <- c(6L, 2L, 3L, 6L, 1L)
    for (X in list(D, design_matrix(M))) {
        A <- X[i, ][, j]
        B <- M[i, j, drop = FALSE]
        expect_identical(gram_diagonal(A), colSums(B * B))
        expect_identical(gram_diagonal(A, w), colSums(B * (w * B)))
        expect_identical(gram_diagonal(A[, c(3L, 5L, 3L)], w), colSums(B * (w * B))[c(3L, 5L, 3L)])
        expect_identical(gram_diagonal(A[integer(), ]), colSums(B[integer(), , drop = FALSE]))
        expect_identical(unname(gram_diagonal(A[, integer()])), numeric())
        expect_error(gram_diagonal(A, w[-1L]), "weights")
        J <- (w * X - X) * 2
        H <- ((w * M - M) * 2)[, j, drop = FALSE]
        expect_identical(gram_diagonal(J[, j], w), colSums(H * (w * H)))
    }
    expect_error(.Call(XtX:::C_xtx_jac_gram_diag, D, 0L, NULL, 1L), "column index")

    ## The two overflowing products cancel. R replays only the exceptional
    ## columns with their original positions, even when a column repeats.
    huge <- .Machine$double.xmax
    w <- c(huge, -huge, 3)
    M <- cbind(missing = c(NA_real_, 0, 0), ok = c(2, 2, 1), nan = c(NaN, 0, 0),
               zero = 0, unused = c(Inf, 1, 0))
    X <- design_matrix(M)[, c(2L, 3L, 1L, 2L, 4L)]
    expect_identical(gram_diagonal(X, w), c(ok = 3, nan = NaN, missing = NA_real_, ok = 3, zero = 0))

    ## Plain integer and logical columns share the same reducer.
    A <- cbind(a = c(2L, 2L, 1L), b = c(NA_integer_, 0L, 0L), c = c(3L, 3L, -2L))
    expect_identical(gram_diagonal(A, w), c(a = 3, b = NA_real_, c = 12))
    L <- cbind(z = c(FALSE, FALSE, TRUE), b = c(TRUE, TRUE, TRUE), m = c(NA, FALSE, FALSE))
    expect_true(within_contract(gram_diagonal(L, c(1e16, 1, -1e16)), c(z = -1e16, b = 1, m = NA_real_), c(1e16, 2e16, 1e16)))
    expect_true(is.nan(gram_diagonal(L, c(Inf, 1, 1))[1L]))
    expect_identical(gram_diagonal(matrix(0L, 0L, 3L)), numeric(3L))
    expect_identical(gram_diagonal(matrix(FALSE, 3L, 0L)), numeric())
    seqs <- 1:12
    dim(seqs) <- c(3L, 4L)
    expect_identical(gram_diagonal(seqs), colSums(seqs^2))
})
