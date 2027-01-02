library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))

    ## The first and last selected entries coincide. The middle entry is
    ## below the error of a projection, and of the final sum.
    d <- data.frame(x = c(1, -2, 3), z = c(2, 1, -3), unused = Inf)
    d$y <- d$x
    M <- as.matrix(d)
    h <- 2^200
    V <- diag(c(h, 1, -h))
    W <- matrix(0, 3, 3)
    W[, 1L] <- c(h, 1, -h)
    check <- function(X) {
        mass <- function(V) unname(rowSums((abs(B) %*% abs(V)) * abs(B)))
        expect_true(within_contract(quadratic_diagonal(X, V), d$z^2, mass(V), 6))
        expect_true(within_contract(quadratic_diagonal(X, W), d$x * d$z, mass(W), 6))
    }
    B <- M[, c(1, 2, 4)]
    for (X in list(B, design_matrix(B), design_matrix(~ 0 + x + z + y, d))) check(X)
    for (X in list(design_matrix(M), design_matrix(~ 0 + x + z + unused + y, d))) {
        check(X[, c(1, 2, 4)])
        check(X[, c(1, 2, 1)])
    }

    d$f <- factor(c("a", "b", "b"))
    F <- design_matrix(~ x + f, d, contrasts.arg = list(f = "contr.treatment"))
    expect_identical(quadratic_diagonal(F[, c(2, 3, 2)], V), c(0, 1, 1))

    ## Losing either unit inside the first projection can overflow the
    ## final product, which the exact sum repairs, or erase the residual of
    ## the two projections, which is within the error.
    check_projection <- function(a, V, expected, mass = 0) {
        X <- matrix(a, 7L, 3L)
        D <- design_matrix(X)
        F <- design_matrix(~ 0 + ., as.data.frame(X))
        for (A in list(X, D, F, D[, c(3, 1, 2)], F[, c(1, 1, 1)])) {
            expect_true(within_contract(quadratic_diagonal(A, V), rep(expected, 7L), mass, 6))
        }
    }
    check_projection(2^485, cbind(c(2^54, -1, -1), 0, 0), .Machine$double.xmax)
    check_projection(1, cbind(c(2^53, 1, 1), c(-2^53, 0, 0), 0), 2, mass = 2^54 + 2)

    ## With finite operands, a zero times an overflowing projection is zero.
    x <- list(names = "x", values = list(rep(2, 3)))
    f <- list(names = "b", codes = c(1L, 2L, 1L), positions = 2L)
    full <- design_blocks(list(x, f), n = 3L)
    selected <- design_blocks(list(f, x), n = 3L)[, 2:1]
    overflow <- matrix(0, 2, 2)
    overflow[1, 2] <- .Machine$double.xmax
    for (A in list(cbind(2, c(0, 1, 0)), full, selected)) {
        expect_identical(quadratic_diagonal(A, overflow), c(0, Inf, 0))
    }

    ## A missing row cannot send the finite row back to host arithmetic.
    A <- rbind(c(1, 2, 1), c(NA_real_, NaN, 1), c(NaN, NA_real_, 1), c(NaN, 0, 1))
    S <- design_matrix(cbind(A, Inf))[, 1:3]
    host <- rowSums((A %*% V) * A)
    for (X in list(A, design_matrix(A), S)) {
        got <- quadratic_diagonal(X, V)
        expect_identical(got[-1L], host[-1L])
        expect_true(within_contract(got[1L], 4, 2 * h + 4, 6))
    }

    options(matprod = "internal")
    for (X in list(A, design_matrix(A), S)) {
        expect_identical(quadratic_diagonal(X, V), rowSums((A %*% V) * A))
    }
})
