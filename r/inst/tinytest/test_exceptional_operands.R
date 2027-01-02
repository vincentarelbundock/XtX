## Cells that are not finite, and worker panels shared by several results
## (review of the accuracy contract).
library(XtX)
source("helpers.R")
if (!at_home()) exit_file("at home only: not run on CRAN")
H <- .Machine$double.xmax
old <- options(xtx.threads = 1L)

for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)

    ## The columns packed for an earlier result
    for (n in c(256L, 5000L)) {
        X <- design_matrix(~x, data.frame(x = seq_len(n) %% 7 + 2))
        y <- matrix(seq_len(32 * n) %% 5, n)
        Y <- design_matrix(y)
        products <- function(X, Y) list(a = crossprod(X), b = crossprod(X, Y))
        step <- design_prepare(products, list(X = X, Y = Y), coefficients = NULL)
        want <- base::crossprod(as.matrix(X), y)
        expect_equivalent(step()$b, want, tolerance = 0)
        expect_equivalent(step(outputs = "b")$b, want, tolerance = 0)
    }

    ## Small normal terms of a level
    X <- design_matrix(~ 0 + f, data.frame(f = factor(rep("a", 3), levels = c("a", "b"))))
    w <- c(2^-969, 2^-1022, -2^-969)
    expect_identical(as.vector(crossprod(X, w)), c(2^-1022, 0))

    ## An exact overflow beside a missing value
    X <- design_matrix(cbind(c(H, -H, H), c(NaN, 1, 1)))
    expect_identical(as.vector(crossprod(X, rep(2, 3))), c(Inf, NaN))

    ## Coefficients that overflow together
    X <- design_matrix(~ x + z, data.frame(x = c(1, 1), z = c(1, 1)))
    V <- rbind(c(0, H, -H), c(H, 1, 0), c(-H, 0, 0))
    expect_equivalent(quadratic_diagonal(X, V), c(1, 1), tolerance = 0)

    ## An infinite value meets columns or coefficients of zeros
    X <- design_matrix(~x, data.frame(x = c(Inf, 1)))
    expect_equivalent(as.vector(X %*% c(0, 0)), c(NaN, 0), tolerance = 0)
    A <- matrix(1, 600, 3)
    A[501, 2] <- Inf
    Z <- matrix(0, 600, 2)
    want <- rbind(0, rep(NaN, 2), 0)
    expect_equivalent(crossprod(design_matrix(A), design_matrix(Z)), want, tolerance = 0)
    expect_equivalent(crossprod(design_matrix(Z), design_matrix(A)), t(want), tolerance = 0)
}
options(old)
