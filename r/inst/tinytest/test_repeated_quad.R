library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, matprod = "default")
    on.exit(options(old))
    d <- data.frame(x = c(3, -3, 6), z = c(2, 1, -2))
    D <- design_matrix(~ 0 + x + z, d)

    ## Column sums are 1, -1, 1: the exact form is x². The first unit is
    ## below the error of a projection.
    h <- 2^53
    V <- cbind(c(h, 1, -h), c(h, -1, -h), c(1, 0, 0))
    mass <- function(j) {
        A <- abs(as.matrix(d)[, j])
        unname(rowSums((A %*% abs(V)) * A))
    }
    expect_true(within_contract(quadratic_diagonal(D[, c(1, 1, 1)], V), d$x^2, mass(c(1, 1, 1)), 6))

    ## The two copies of x cancel in the first projection, leaving z.
    ## The other projections are zero, so the quadratic form is x*z.
    V <- matrix(0, 3, 3)
    V[, 1] <- c(2^60, 1, -2^60)
    expect_true(within_contract(quadratic_diagonal(D[, c(1, 2, 1)], V), d$x * d$z, mass(c(1, 2, 1)), 6))
})
