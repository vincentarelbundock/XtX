## Few rows and many columns: threads share the columns of one result.
## Taller designs share the rows. Both agree with base R.
library(XtX)
library(tinytest)
old <- options(xtx.threads = 1L)
close_to <- function(a, b, X, Y = X, w = 1) {
    size <- sqrt(outer(colSums(abs(w) * X^2), colSums(abs(w) * Y^2)))
    expect_true(all(abs(unname(a) - unname(b)) <= 1e-13 * size))
}
set.seed(48)
for (n in c(700L, 3000L)) {
    M <- matrix(rnorm(n * 290), n)
    M[, 3] <- M[, 2] * c(1, -1)     # a sum that nearly vanishes
    X <- M[, 1:150]
    Y <- M[, 151:290]
    Dx <- design_matrix(X)
    Dy <- design_matrix(Y)
    w <- rnorm(n)
    for (threads in c(1L, 2L, 3L)) {
        options(xtx.threads = threads)
        G <- crossprod(Dx)
        close_to(G, base::crossprod(X), X)
        expect_identical(G, t(G))
        H <- crossprod(Dx, w * Dx)
        close_to(H, base::crossprod(X, w * X), X, w = w)
        expect_identical(H, t(H))
        close_to(crossprod(Dx, Dy), base::crossprod(X, Y), X, Y)
        close_to(crossprod(Dx, w * Dy), base::crossprod(X, w * Y), X, Y, w = w)
    }
    ## A missing value reaches the same cells on any number of threads.
    X[5, 140] <- NA
    options(xtx.threads = 2L)
    expect_identical(unname(is.na(crossprod(design_matrix(X)))), unname(is.na(base::crossprod(X))))
}
options(old)
