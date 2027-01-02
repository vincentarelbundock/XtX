if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

## Plain integer and logical matrices use the same diagonal reducer.
local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    huge <- .Machine$double.xmax
    A <- cbind(ok = c(2L, 2L), missing = c(NA_integer_, 1L))
    expect_identical(gram_diagonal(A, c(huge, -huge)), c(ok = 0, missing = NA_real_))
    expect_identical(typeof(A), "integer")
    B <- cbind(ok = c(TRUE, TRUE, TRUE), zero = c(TRUE, FALSE, TRUE))
    expect_true(within_contract(gram_diagonal(B, c(1e16, 1, -1e16)), c(ok = 1, zero = 0), 2e16, n = 3))
    expect_identical(typeof(B), "logical")
    expect_identical(gram_diagonal(matrix(c(TRUE, NA), 2L)), NA_real_)
    expect_true(is.nan(gram_diagonal(matrix(c(0L, 1L), 2L), c(Inf, 1))))
})

## The score uses the original response and rounded design entries.
local({
    old <- options(xtx.threads = 1L, xtx.dedup = TRUE, xtx.structured = FALSE)
    on.exit(options(old))
    D <- design_matrix(~ 0 + x, data.frame(x = rep(1, 3)))
    u <- c(1e16, 1, -1e16)
    expect_true(within_contract(as.vector(crossprod(D, u)), 1, 2e16, n = 3))
    expect_true(within_contract(as.vector(crossprod(D, cbind(u, -u))), c(1, -1), 2e16, n = 3))

    options(xtx.structured = TRUE)
    eps <- .Machine$double.eps
    D <- design_matrix(~ 0 + x, data.frame(x = c(1 - eps, 1)))
    expect_identical(as.vector(crossprod(c(1 + eps, 1) * D, c(1, -1))), 0)
})

# Duplicate the numeric variables in the interactions to force a separate
# accumulation with identical values, column order and reduction sizes.
set.seed(572)
n <- 16385L
d <- data.frame(
    g = factor(sample.int(7L, n, TRUE)),
    h = factor(sample.int(7L, n, TRUE)),
    x = rnorm(n), y = rnorm(n)
)
d$z <- I(matrix(rnorm(2L * n), n))
d$x2 <- d$x * 1
d$y2 <- d$y * 1
d$z2 <- I(d$z * 1)
w <- runif(n)
w[seq(1L, n, 5L)] <- 0
rhs <- rnorm(n)
for (contrast in c("contr.treatment", "contr.sum")) {
    contrasts(d$g) <- contrast
    Y <- design_matrix(~ g + h + x + y + z + g:x2 + g:y2 + g:z2 + h:x2, d)
    # Use exactly the same formula so R assigns the same contrasts.
    X <- Y
    X$vars$x2 <- X$vars$x
    X$vars$y2 <- X$vars$y
    X$vars$z2 <- X$vars$z
    expect_identical(as.matrix(X), as.matrix(Y))
    for (weights in list(NULL, w)) {
        a <- if (is.null(weights)) crossprod(X) else crossprod(X, X * weights)
        b <- if (is.null(weights)) crossprod(Y) else crossprod(Y, Y * weights)
        # Shared sums come from other blocks than separate ones, and can
        # round differently. Each cell stays accurate by itself.
        expect_true(all(abs(a - b) <= 1e-12 * abs(b)))
        M <- as.matrix(X)
        wy <- if (is.null(weights)) rhs else weights * rhs
        expect_true(all(abs(crossprod(X, wy) - crossprod(Y, wy)) <= 1e-12 * abs(crossprod(Y, wy))))
        expect_equal(unname(crossprod(X, wy)), unname(crossprod(M, wy)))
        expect_equal(unname(a), unname(crossprod(M, if (is.null(weights)) M else weights * M)))
    }
}
