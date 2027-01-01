if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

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
        expect_identical(a, b)
        M <- as.matrix(X)
        wy <- if (is.null(weights)) rhs else weights * rhs
        expect_identical(crossprod(X, wy), crossprod(Y, wy))
        expect_equal(unname(crossprod(X, wy)), unname(crossprod(M, wy)))
        expect_equal(unname(a), unname(crossprod(M, if (is.null(weights)) M else weights * M)))
    }
}
