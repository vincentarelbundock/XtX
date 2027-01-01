if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
local({
    set.seed(472)
    n <- 4096L
    make_factor <- function(k) factor(sample(rep_len(seq_len(k), n)))
    X <- design_matrix(~ f + x, data.frame(f = make_factor(64), x = rnorm(n)))
    Y <- design_matrix(~ g + y, data.frame(g = make_factor(65), y = sample.int(10L, n, TRUE)))
    # The first factor grid exceeds n. The second is mostly empty.
    # Check the same product on each side of the old table budget.
    product <- function(X, Y, w) list(G = crossprod(X, Y * w))
    compare <- function(X, Y, w) {
        ref <- unname(crossprod(as.matrix(X), w * as.matrix(Y)))
        step <- design_prepare(product, list(X = X, Y = Y), coefficients = NULL, rows = "w")
        expect_equal(unname(crossprod(X, Y * w)), ref, tolerance = 1e-10)
        expect_equal(step(w = w)$G, ref, tolerance = 1e-10)
    }
    compare(X, Y, runif(n))
    A <- design_matrix(~ f, data.frame(f = make_factor(160)))
    B <- design_matrix(~ g, data.frame(g = make_factor(128)))
    compare(A, B, rep(1, n))
    expect_equal(unname(crossprod(A, B)), unname(crossprod(as.matrix(A), as.matrix(B))))
})
