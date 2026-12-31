## Selected numeric products share the same direct kernel for a triangle
## and a rectangle. Exercise both layouts with and without column maps.
library(XtX)
local({
    old <- XtX:::xtx_min_chunk_rows(1L)
    on.exit(XtX:::xtx_min_chunk_rows(old))
    set.seed(2)
    n <- 101L
    x <- design_matrix(~ ., as.data.frame(matrix(rnorm(n * 55L), n)))
    y <- design_matrix(~ ., as.data.frame(matrix(rnorm(n * 36L), n)))
    X <- as.matrix(x)
    Y <- as.matrix(y)
    a <- c(10L, 1L, 10L, 3:47)
    b <- c(8L, 2L, 8L, 1L, 4:34)
    w <- rnorm(n)
    codes <- rep_len(0:3, n)
    sel <- XtX:::xtx_gram_sel
    near <- function(z, ref) expect_equal(unname(z), unname(ref), tolerance = 1e-11)

    ## More than 1,024 products per row forces an interrupt boundary
    ## inside the row. Preserve repeated columns and weight the left side.
    near(sel(x, NULL, a, b, weights = w), crossprod(w * X[, a], X[, b]))
    near(sel(x, NULL, NULL, b), crossprod(X, X[, b]))
    near(sel(x, y, a, NULL), crossprod(X[, a], Y))
    near(sel(x, y, NULL, b, weights = w), crossprod(w * X, Y[, b]))
    near(sel(x, NULL, a, a, weights = w), crossprod(w * X[, a], X[, a]))
    by_group <- sel(x, y, a, b, codes, 3L, w)
    for (g in 1:3) {
        i <- codes == g
        near(by_group[,, g], crossprod(w[i] * X[i, a], Y[i, b]))
    }
})

## Extreme products need exponent splitting when the first multiply
## would overflow or underflow. Pass the weights directly to the kernel.
local({
    x <- design_matrix(~ 0 + a + b + c, data.frame(a = c(1e200, 1e-200),
                                                   b = c(1e-200, 1e200), c = 1))
    got <- .Call(XtX:::C_xtx_jac_gram_sel, XtX:::as_jac(x), NULL,
                 c(1L, 3L), c(2L, 3L, 2L), c(1e200, 1e-200), NULL, 1:2, 2L, 1L)
    expect_equal(got[1L, 1L, 1L] / 1e200, 1)
    expect_equal(got[1L, 1L, 2L] / 1e-200, 1)
    expect_identical(got[, 1L, ], got[, 3L, ])
    expect_equal(got[2L, 1L, ], c(1, 1))
})

## Multiple BLAS panels, a short final panel and an unsafe value after
## the first block. A fallback must resume without dropping or doubling rows.
local({
    set.seed(452)
    n <- 8201L
    X <- matrix(rnorm(n * 38L), n)
    a <- c(1L, 3:35, 3L)
    b <- c(38:20, 20L)
    w <- runif(n, -1, 1)
    for (unsafe in c(FALSE, TRUE)) {
        if (unsafe) {
            X[4099, 3L] <- 1e180
            w[4099] <- 1e-180
        }
        J <- XtX:::as_jac(design_matrix(~ 0 + ., as.data.frame(X)))
        for (threads in c(1L, 4L)) {
            gram <- function(cy, weights) .Call(XtX:::C_xtx_jac_gram_sel,
                J, NULL, a, cy, weights, NULL, NULL, 1L, threads)
            L <- X[, a]
            expect_equal(gram(b, w), crossprod(w * L, X[, b]), tolerance = 1e-10)
            if (!unsafe) {
                expect_equal(gram(NULL, NULL), crossprod(L), tolerance = 1e-10)
                expect_equal(gram(NULL, w), crossprod(w * L, L), tolerance = 1e-10)
            }
        }
    }
})
