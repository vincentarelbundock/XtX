library(XtX)

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))

    ## The first and last selected entries coincide. The middle entry
    ## survives cancellation, both in a projection and in the final sum.
    d <- data.frame(x = c(1, -2, 3), z = c(2, 1, -3), unused = Inf)
    d$y <- d$x
    M <- as.matrix(d)
    h <- 2^200
    V <- diag(c(h, 1, -h))
    W <- matrix(0, 3, 3)
    W[, 1L] <- c(h, 1, -h)
    check <- function(X) {
        expect_identical(quadratic_diagonal(X, V), d$z^2)
        expect_identical(quadratic_diagonal(X, W), d$x * d$z)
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

    ## A missing row cannot send the finite row back to host arithmetic.
    A <- rbind(c(1, 2, 1), c(NA_real_, NaN, 1), c(NaN, NA_real_, 1), c(NaN, 0, 1))
    S <- design_matrix(cbind(A, Inf))[, 1:3]
    host <- rowSums((A %*% V) * A)
    for (X in list(A, design_matrix(A), S)) {
        expect_identical(quadratic_diagonal(X, V), c(4, host[-1]))
    }

    options(matprod = "internal")
    for (X in list(A, design_matrix(A), S)) {
        expect_identical(quadratic_diagonal(X, V), rowSums((A %*% V) * A))
    }
})
