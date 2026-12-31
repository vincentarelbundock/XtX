if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
local({
    set.seed(472)
    n <- 4096L
    make_factor <- function(k) factor(sample(rep_len(seq_len(k), n)))
    X <- design_matrix(~ f + x, data.frame(f = make_factor(64), x = rnorm(n)))
    Y <- design_matrix(~ g + y, data.frame(g = make_factor(65), y = sample.int(10L, n, TRUE)))
    # The 64 x 65 grid exceeds n. All term pairs together still fit
    # the row work budget, including two scalar terms per design.
    size <- (64 + 2) * (65 + 2)
    w <- runif(n)
    z <- .Call(XtX:::C_xtx_cross, X, Y, w, size, 1L)
    expect_equal(z, unname(crossprod(as.matrix(X), w * as.matrix(Y))), tolerance = 1e-10)
    expect_null(.Call(XtX:::C_xtx_cross, X, Y, w, size - 1, 1L))
    # At most two active entries per row on each side. A large empty
    # grid should still fall back even if the caller allows a large table.
    A <- design_matrix(~ f, data.frame(f = make_factor(160)))
    B <- design_matrix(~ g, data.frame(g = make_factor(128)))
    expect_null(.Call(XtX:::C_xtx_cross, A, B, NULL, 1e6, 1L))
})
