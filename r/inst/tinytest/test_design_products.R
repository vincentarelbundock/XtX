if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

set.seed(910)
n <- 17531L
d <- data.frame(x = rnorm(n), f = gl(4, 3, n), g = gl(3, 7, n))
Y <- cbind(first = rnorm(n), second = runif(n))
w <- rnorm(n)
w[1:30] <- 0
off <- runif(n)
D <- design_matrix(~ x + f + g, d)
for (x in list(as.matrix(D), design_matrix(~ x, d), design_matrix(~ f*x, d), D,
               design_matrix(~ f*g, d), D[, 1:3], w * D)) {
    X <- as.matrix(x)
    p <- ncol(X)
    b <- rnorm(p)
    V <- matrix(rnorm(p*p), p)
    xb <- as.vector(X %*% b)
    eta <- xb + off
    q <- unname(rowSums((X %*% V) * X))
    ref <- list(ytwy = crossprod(Y, w*Y), xtx = crossprod(X), xtwy = crossprod(X, w*Y),
                xty = crossprod(X, Y), yty = crossprod(Y), xtwx = crossprod(X, w*X),
                diag_xtwx = diag(crossprod(X, w*X)), diag_xtx = diag(crossprod(X)),
                xb = xb, diag_xvxt = q, eta = eta)
    ans <- local({
        pred <- x %*% b
        list(ytwy = crossprod(Y, w * Y), xtx = crossprod(x), xtwy = crossprod(x, w * Y),
             xty = crossprod(x, Y), yty = crossprod(Y), xtwx = crossprod(x, w * x),
             diag_xtwx = gram_diagonal(x, w), diag_xtx = gram_diagonal(x),
             xb = pred, diag_xvxt = quadratic_diagonal(x, V), eta = pred + off)
    })
    ans$xb <- as.vector(ans$xb)
    ans$eta <- as.vector(ans$eta)
    expect_equal(ans, ref)
    # Request the diagonals without allocating either Gram.
    small <- list(xty = crossprod(x, Y), diag_xtx = gram_diagonal(x),
             diag_xtwx = gram_diagonal(x, w), xtwy = crossprod(x, w * Y))
    expect_equal(small, ref[names(small)])
}

D <- design_matrix(~ x + f, d)
# Non-finite responses and weights propagate as in base R.
X <- as.matrix(D)
for (bad in c(NA, NaN, Inf, -Inf)) {
    y <- replace(d$x, 4, bad)
    expect_equal(list(crossprod(D), crossprod(D, y)),
                 list(crossprod(X), crossprod(X, y)))
    weights <- replace(w, 4, bad)
    expect_equal(list(crossprod(D, weights * D), crossprod(D, weights * Y), gram_diagonal(D, weights)), list(crossprod(X, weights * X), crossprod(X, weights * Y), diag(crossprod(X, weights * X))))
}
expect_error(list(crossprod(D), crossprod(D, Y[-1, ])))

# The covariance may be nonsymmetric. Reuse the same design across
# changing coefficient vectors and check the original predictor order.
local({
    old <- options(xtx.threads = 2L)
    on.exit(options(old))
    for (A in list(D, as.matrix(D), design_matrix(~ x*f, d), design_matrix(~ f*g, d),
                   design_matrix(~ x + g, d, contrasts.arg = list(g = "contr.sum")),
                   design_matrix(~ x + I(x^2), d), D*w, D[, c(3, 1, 3)], D[, 1:3], design_matrix(~ x + I(x^2), d)[, 1:2], D + 2*D)) {
        X <- as.matrix(A)
        p <- ncol(X)
        V <- matrix(rnorm(p*p), p)
        for (b in list(rnorm(p), rnorm(p))) {
            a <- local({
                pred <- A %*% b
                list(diag_xvxt = quadratic_diagonal(A, V), xb = pred, eta = pred + off)
            })
            expect_equal(as.vector(a$xb), as.vector(X %*% b))
            expect_equal(as.vector(a$eta), as.vector(X %*% b) + off)
            expect_equal(a$diag_xvxt, unname(rowSums((X %*% V) * X)))
        }
    }
    d <- data.frame(x = c(1, 1), f = factor(c("a", "b")))
    for (f in list(~ f*x, ~ x*f)) {
        A <- design_matrix(f, d)
        b <- c(1e16, -1e16, 1, 0)
        V <- diag(4)
        pair <- list(xb = A %*% b, q = quadratic_diagonal(A, V))
        want <- if (colnames(A)[2L] == "x") c(0, 1) else c(1e16, 1)
        mass <- as.vector(abs(as.matrix(A)) %*% abs(b))
        expect_true(within_contract(as.vector(pair$xb), want, mass, 4))
        expect_identical(as.vector(pair$q), as.vector(rowSums(as.matrix(A)^2)))
    }
})

# Predictions and diagonals accept rows that are not finite, and no rows:
# the values of the dense computation, one output at a time or together.
local({
    old <- options(na.action = "na.pass")
    on.exit(options(old))
    d <- data.frame(x = c(1, Inf, NaN, NA, 2, -3), z = c(0.5, 1, 2, -1, 0, 3), f = factor(c("a", "b", "a", "b", "b", "a")))
    good <- c(1, 5, 6)
    D <- design_matrix(~ x * f + z, d)
    D0 <- design_matrix(~ x * f + z, transform(d, z = z - 1, x = 2 * x))
    w <- c(1, -2, 0, 3, 0.5, 1)
    off <- c(1, 2, 3, 4, 5, 6) / 7
    request <- function(x, b, V, w, off) {
        ans <- local({
            pred <- x %*% b
            list(xb = pred, eta = pred + off, diag_xvxt = quadratic_diagonal(x, V),
                 diag_xtx = gram_diagonal(x), diag_xtwx = gram_diagonal(x, w))
        })
        ans$xb <- as.vector(ans$xb)
        ans$eta <- as.vector(ans$eta)
        ans
    }
    for (x in list(D, as.matrix(D), 2 * D - D0, w * D, D[, 1:3], D[, c(2, 1, 2)], design_matrix(~ x, d),
                   design_matrix(~ x + f, d, contrasts.arg = list(f = "contr.sum")))) {
        p <- ncol(x)
        b <- seq_len(p) / p
        V <- matrix(rnorm(p * p), p)
        X <- unname(as.matrix(x))
        ref <- list(xb = as.vector(x %*% b), eta = as.vector(x %*% b) + off, diag_xvxt = quadratic_diagonal(x, V),
                    diag_xtx = gram_diagonal(x), diag_xtwx = gram_diagonal(x, w))
        ans <- request(x, b, V, w, off)
        expect_equal(ans, ref)
        # the bad rows do not change the others
        expect_equal(ans$xb[good], drop(X[good, ] %*% b))
        expect_equal(ans$diag_xvxt[good], rowSums((X[good, ] %*% V) * X[good, ]))
        expect_identical(is.finite(ans$diag_xvxt), seq_len(6L) %in% good)
        # no rows
        zero <- x[0L, , drop = FALSE]
        empty <- list(xb = numeric(), eta = numeric(), diag_xvxt = numeric(),
                      diag_xtx = 0 * gram_diagonal(x[good, , drop = FALSE]))
        empty$diag_xtwx <- empty$diag_xtx
        expect_equal(request(zero, b, V, w[0L], off[0L]), empty)
        expect_error(quadratic_diagonal(x, replace(V, 1L, Inf)))
    }
    expect_error(gram_diagonal(data.frame(x = 1)))
    expect_error(gram_operator(D, rhs = w), "finite design")
})
