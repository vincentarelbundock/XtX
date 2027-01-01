library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, matprod = "default")
    on.exit(options(old))
    d <- data.frame(x = c(3, -3, 6), z = c(2, 1, -2))
    D <- design_matrix(~ 0 + x + z, d)

    ## Column sums are 1, -1, 1. Summing the coefficients first in
    ## binary64 loses the first unit, so a repeated x gives 0 instead of x².
    h <- 2^53
    V <- cbind(c(h, 1, -h), c(h, -1, -h), c(1, 0, 0))
    expect_identical(quadratic_diagonal(D[, c(1, 1, 1)], V), d$x^2)

    ## The two copies of x cancel in the first projection, leaving z.
    ## The other projections are zero, so the quadratic form is x*z.
    V <- matrix(0, 3, 3)
    V[, 1] <- c(2^60, 1, -2^60)
    expect_identical(quadratic_diagonal(D[, c(1, 2, 1)], V), d$x * d$z)
})
