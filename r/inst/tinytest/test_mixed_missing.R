if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

## Base R can retain a different missing value for crossprod and
## colSums on the same rows. Use each original operation as its oracle.
local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    d <- data.frame(x = c(1, -1, 0, 3), f = factor(c("a", "b", "a", "b")))
    Z <- cbind(1, d$x, c(0, 1, 0, 1))
    designs <- list(dense = design_matrix(Z), term = design_matrix(~ 0 + Z, list(Z = Z)),
                    mixed = design_matrix(~ x + f, d), interaction = design_matrix(~ 0 + x:f, d))
    cases <- list(na_first = c(NA_real_, NaN, 1, 2), nan_first = c(NaN, NA_real_, 1, 2),
                  overlap = c(Inf, NA_real_, NaN, -Inf), opposite = c(Inf, -Inf, 1, 2),
                  positive = c(Inf, 1, 2, 3), negative = c(-Inf, 1, 2, 3))
    for (layout in names(designs)) {
        D <- designs[[layout]]
        X <- as.matrix(D)
        b <- rep(1, ncol(X))
        for (key in names(cases)) {
            w <- cases[[key]]
            scaled <- D * w
            ref <- X * w
            info <- paste(layout, key)
            expect_true(same_numbers(crossprod(D, w), crossprod(X, w)), info = paste(info, "score"))
            expect_true(same_numbers(crossprod(D, scaled), crossprod(X, ref)), info = paste(info, "weighted"))
            expect_true(same_numbers(crossprod(D, weights = w), crossprod(X, ref)), info = paste(info, "weights"))
            expect_true(same_numbers(crossprod(scaled), crossprod(ref)), info = paste(info, "square"))
            expect_true(same_numbers(colSums(scaled), colSums(ref)), info = paste(info, "sum"))
            expect_true(same_numbers(as.matrix(scaled), ref), info = paste(info, "scale"))
            expect_true(same_numbers(scaled %*% b, ref %*% b), info = paste(info, "prediction"))
        }
    }
})
