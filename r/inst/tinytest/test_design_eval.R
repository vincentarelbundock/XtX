if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")
set.seed(614)
n <- 24431L
d <- data.frame(x = rnorm(n), z = runif(n), g = factor(sample(1:5, n, TRUE)))
y <- rnorm(n)
w <- runif(n)
off <- rnorm(n)
D <- design_matrix(~ x + z, d)
for (A in list(D, as.matrix(D), design_matrix(~ 0 + x + z, d),
               design_matrix(~ poly(x, 3), d), design_matrix(~ g, d),
               design_matrix(~ g*x, d), design_matrix(~ x*g, d),
               design_matrix(~ x*g, d, contrasts.arg = list(g = "contr.sum")),
               design_matrix(~ x*z, d), w*D, D[, 1:2])) {
    X <- as.matrix(A)
    b <- rnorm(ncol(X))
    e <- drop(X %*% b) + off
    a <- local({
        pred <- A %*% b + off
        r <- pred - y
        list(value = sum(w * r^2) / 2, gradient = crossprod(A, w * r),
             hessian = crossprod(A, w * A), eta = pred)
    })
    expect_equal(a$value, sum(w * (e - y)^2) / 2)
    expect_equal(drop(a$eta), e, check.attributes = FALSE)
    expect_equal(a$gradient, crossprod(X, w * (e - y)))
    expect_equal(a$hessian, crossprod(X, X * w))
    expect_equal(gram_operator(A, w)$mult(b), drop(crossprod(X, w * drop(X %*% b))))
}

## Cancellation in both group layouts loses at most the error of a projection.
d <- data.frame(x = c(1, 1), g = factor(c("a", "b")))
for (f in list(~ x*g, ~ g*x)) {
    D <- design_matrix(f, d)
    b <- c(1e16, -1e16, 1, 0)
    ref <- if (colnames(D)[2L] == "x") c(0, 1) else c(1e16, 1)
    a <- local({
        pred <- D %*% b
        list(eta = pred, gradient = crossprod(D, pred))
    })
    M <- unname(model.matrix(f, d))
    mass <- drop(abs(M) %*% abs(b))
    expect_true(within_contract(as.vector(a$eta), ref, mass, 4))
    expect_true(within_contract(as.vector(D %*% b), ref, mass, 4))
    ## (the rows of these sums were rounded before)
    want <- drop(crossprod(M, ref))
    mass <- drop(crossprod(M, mass))
    expect_true(within_contract(unname(gram_operator(D)$mult(b)), want, mass, 4 + 520))
    expect_true(within_contract(as.vector(a$gradient), want, mass, 4 + 520))
}

## Mixed index-coded designs handle full curvature in tiles.
local({
    set.seed(431)
    n <- 31007L
    d <- data.frame(x = rnorm(n), z = rnorm(n), g = gl(6L, 1L, n), h = gl(5L, 9L, n))
    d$M <- I(matrix(rnorm(3L*n), n))
    y <- rnorm(n)
    w <- rnorm(n)
    off <- runif(n)
    rhs <- cbind(y, w)
    old <- options(xtx.threads = 2L)
    on.exit(options(old))
    for (f in list(~ x + g, ~ x*g + z, ~ 0 + g + h + x, ~ g + M, ~ g + x:g + z:h)) {
        D <- design_matrix(f, d)
        X <- model.matrix(f, d)
        b <- rnorm(ncol(X))
        V <- diag(ncol(X))
        eta <- drop(X %*% b) + off
        z <- local({
            r <- D %*% b + off - y
            q <- quadratic_diagonal(D, V)
            list(value = sum(q), diag_xvxt = q, gradient = crossprod(D, r),
                 hessian = crossprod(D, w * D), xty = crossprod(D, rhs),
                 scores = design_statistic(D, "sum", by = d$h, weights = r))
        })
        expect_equal(z$value, sum(X^2))
        expect_equal(z$diag_xvxt, rowSums(X^2), check.attributes = FALSE)
        expect_equal(z$hessian, crossprod(X, w * X))
        expect_equal(z$gradient, crossprod(X, eta - y))
        expect_equal(z$scores, rowsum(X * (eta - y), d$h))
        expect_equal(z$xty, crossprod(X, rhs))
    }
})

## Signed Gram weights must not leak into the unweighted right hand side.
local({
    d <- data.frame(x = c(1, 1, 1, 2, 3), g = factor(c(2, 2, 2, 1, 3)),
                    h = factor(c(1, 1, 1, 2, 2)))
    D <- design_matrix(~ x*g + h, d)
    Y <- cbind(y = c(1e16, 1, -1e16, -3, 2), z = 1:5)
    w <- c(-1, 2, 0, 1, 3)
    z <- list(xty = crossprod(D, Y), xtwx = crossprod(D, w * D), first = crossprod(D, Y[, 1L]),
             scores = design_statistic(D, "sum", by = d$h, weights = Y[, 1L]))
    expect_identical(z$xty, crossprod(D, Y))
    ## The first three identical design rows contribute exactly one copy.
    M <- as.matrix(D)
    exact <- M[1L, ] - 3 * M[4L, ] + 2 * M[5L, ]
    expect_equal(z$first[, 1L], exact)
    expect_identical(crossprod(D, Y[, 1L])[, 1L], z$xty[, 1L])
    expect_equal(z$xtwx, crossprod(M, w * M))
    expect_equal(z$scores[1L, ], M[1L, ])
    expect_equal(colSums(z$scores), exact)
})
