if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))
    a <- 2^70
    d <- data.frame(x = c(a, 1, -a, a, -3, -a), f = gl(2, 3))
    M <- model.matrix(~ x * f, d)
    W <- cbind(one = rep(1, 6), split = rep(c(-1, 2), each = 3L))
    j <- c(4L, 2L, 4L, 1L)
    expected <- cbind(one = c(-3, -2, -3, 6), split = c(-6, -7, -6, 3))
    rownames(expected) <- colnames(M)[j]
    mass <- base::crossprod(abs(M[, j]), abs(W))
    grouped <- cbind(c(0, 1, 0, 3), c(0, -1, 0, -3),
                     c(-3, -3, -3, 3), c(-6, -6, -6, 6))
    for (D in list(design_matrix(M), design_matrix(~ x * f, d))) {
        S <- D[, j]
        expect_true(within_contract(crossprod(S, W), expected, mass))
        expect_true(within_contract(crossprod(W, S), t(expected), t(mass)))
        expect_identical(colSums(S), expected[, 1L])
        expect_identical(colMeans(S), expected[, 1L] / nrow(W))
        expect_identical(design_statistic(S, "sum"), colSums(S))
        expect_identical(design_statistic(S, "mean"), colMeans(S))
        expect_identical(XtX:::xtx_crossprod_kernel(S, W, as.integer(d$f), 2L), grouped)
    }

    ## A response multiplies completed entries. Underflow in their last
    ## scale cannot be undone, and a sum must finish before an outer scale.
    T <- design_matrix(cbind(u = 1, v = .Machine$double.xmax))
    small <- ((T * 1e-300) * 1e-100)[, 1L]
    expect_identical(as.vector(crossprod(small, 1e100)), 0)
    expect_identical(as.vector(crossprod((2 * (T - T))[, 2L], 1)), 0)

    ## Missing values outside the selection do not contribute. The two
    ## kinds of missing value inside it follow the corresponding host call.
    m <- cbind(a = c(NA_real_, 1, 2), b = c(NaN, 2, 3), x = 1:3, excluded = Inf)
    D <- design_matrix(m)
    j <- c(3L, 2L, 1L, 2L)
    W <- cbind(u = 1:3, v = -2)
    X <- m[, j]
    for (S in list(D[, j], (D * 1)[, j])) {
        expect_identical(crossprod(S, W), crossprod(X, W))
        expect_identical(is.nan(crossprod(S, W)), is.nan(crossprod(X, W)))
        expect_identical(is.nan(crossprod(W, S)), is.nan(crossprod(W, X)))
        expect_identical(colSums(S), colSums(X))
        expect_identical(is.nan(colSums(S)), is.nan(colSums(X)))
    }
})
