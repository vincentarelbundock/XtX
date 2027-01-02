if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))

    ## In each group the weights sum to 2. An unprotected sequential
    ## sum loses one unit, even when the weighted numerator is accurate.
    ## Without groups, the numerator is a numeric product, with its error.
    key <- rep(c(2L, 1L), 4L)
    w <- rep(c(2^54, 1, -2^54, 1), each = 2L)
    X <- cbind(a = c(2, 4), b = c(3, -2))[rep(1:2, 4L), ]
    d <- as.data.frame(X)
    D <- design_matrix(~ 0 + a + b, d)
    expect <- rbind("1" = X[2L, ], "2" = X[1L, ])
    g <- design_groups(d, key)
    h <- design_groups(d, key, levels = data.frame(key = c(2L, 3L, 1L)))
    expected.h <- rbind("2" = X[1L, ], "3" = c(NaN, NaN), "1" = X[2L, ])
    mass <- colSums(abs(X * w))
    for (x in list(X, d, design_matrix(X), D)) {
        expect_true(within_contract(design_statistic(x, "sum", weights = w), c(a = 12, b = 2), mass, n = 8))
        expect_true(within_contract(design_statistic(x, "mean", weights = w), c(a = 3, b = 0.5), mass / 4, n = 8))
        expect_identical(design_statistic(x, "sum", key, w), 2 * expect)
        expect_identical(design_statistic(x, "mean", key, w), expect)
        expect_identical(design_statistic(x, "mean", g, w), expect)
        expect_identical(design_statistic(x, "mean", w * g), expect)
        expect_identical(design_statistic(x, "mean", h, w), expected.h)
        expect_identical(design_statistic(x, "mean", list(g, h, g), w), list(expect, expected.h, expect))
    }
    expect_true(within_contract(design_statistic(X[, 1L], "mean", weights = w), 3, mass[[1L]] / 4, n = 8))
    expect_identical(as.vector(design_statistic(X[, 1L], "mean", key, w)), c(4, 2))
    missing <- design_groups(d, key, levels = data.frame(key = 2L))
    expect_error(design_statistic(X, "mean", missing, w), "no level")

    ## Finite cells in other columns must retain their accurate sums.
    M <- cbind(X, c = c(NA_real_, NaN, rep(1, 6L)))
    res <- design_statistic(M, "mean", key, w)
    expect_identical(res[, 1:2], expect)
    expect_true(is.nan(res[1L, 3L]))
    expect_true(is.na(res[2L, 3L]) && !is.nan(res[2L, 3L]))
    empty <- X[integer(), , drop = FALSE]
    for (stat in c("sum", "mean")) {
        expect_identical(dim(design_statistic(empty, stat, integer(), numeric())), c(0L, 2L))
    }
})
