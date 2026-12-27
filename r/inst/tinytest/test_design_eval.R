if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(614)
n <- 24431L
d <- data.frame(x = rnorm(n), z = runif(n), g = factor(sample(1:5, n, TRUE)))
y <- rnorm(n)
w <- runif(n)
off <- rnorm(n)
F <- function(eta, rows, order) {
    r <- eta - y[rows]
    list(value = sum(w[rows] * r^2)/2,
         d1 = if (order > 0) w[rows] * r,
         d2 = if (order == 2) w[rows])
}
D <- design_matrix(~ x + z, d)
for (A in list(D, as.matrix(D), design_matrix(~ 0 + x + z, d),
               design_matrix(~ poly(x, 3), d), design_matrix(~ g, d),
               design_matrix(~ g*x, d), design_matrix(~ x*g, d),
               design_matrix(~ x*g, d, contrasts.arg = list(g = "contr.sum")),
               design_matrix(~ x*z, d), w*D, D[, 1:2])) {
    X <- as.matrix(A)
    b <- rnorm(ncol(X))
    e <- drop(X %*% b) + off
    ref <- F(e, seq_len(n), 2L)
    a <- design_products(A, b, F, offset = off, outputs = c("value", "gradient", "hessian", "eta"))
    expect_equal(a$value, ref$value)
    expect_equal(a$eta, e, check.attributes = FALSE)
    expect_equal(a$gradient, drop(crossprod(X, ref$d1)))
    expect_equal(a$hessian, crossprod(X, X*w))
    expect_equal(design_products(A, b, F, outputs = "value", offset = off), a["value"])
    expect_equal(design_products(A, b, F, outputs = c("value", "gradient"), offset = off), a[c("value","gradient")])
    expect_equal(gram_operator(A, w)$mult(b), drop(crossprod(X, w*drop(X%*%b))))
}
calls <- 0L
count <- function(eta, rows, order) {
    calls <<- calls + 1L
    F(eta, rows, order)
}
invisible(design_products(D, 1:3, count, outputs = c("value", "gradient", "hessian")))
expect_true(calls > 1L)
expect_error(design_products(D, 1:3, function(...) list(value = 0), outputs = c("value", "gradient", "hessian")))
expect_error(design_products(D, 1:3, function(...) stop("callback failed"), outputs = c("value", "gradient", "hessian")), "callback failed")
expect_error(design_products(D, 1:3, F, outputs = "unknown"))
expect_error(design_products(D, 1:3, F, offset = 1, outputs = c("value", "gradient", "hessian")))
expect_error(design_products(D, 1:2, F, outputs = "value"))
expect_error(design_products(D, 1:3, function(...) list(value = Inf), outputs = "value"))

## Preserve formula order under cancellation in both group layouts.
d <- data.frame(x = c(1, 1), g = factor(c("a", "b")))
for (f in list(~ x*g, ~ g*x)) {
    D <- design_matrix(f, d)
    b <- c(1e16, -1e16, 1, 0)
    ref <- if (colnames(D)[2L] == "x") c(0, 1) else c(1e16, 1)
    a <- design_products(D, b, function(e, rows, order)
        list(value = sum(e), d1 = e, d2 = rep(1, length(e))), outputs = c("value", "gradient", "hessian", "eta"))
    expect_equal(a$eta, ref, check.attributes = FALSE)
    expect_equal(drop(D %*% b), ref, check.attributes = FALSE)
    expect_equal(gram_operator(D)$mult(b), drop(crossprod(model.matrix(f, d), ref)))
    expect_equal(a$gradient, gram_operator(D)$mult(b))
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
        tiles <- 0L
        callback <- function(e, rows, order, q) {
            tiles <<- tiles + 1L
            list(value = sum(q), d1 = e - y[rows], d2 = w[rows])
        }
        z <- design_products(D, b, callback, offset = off, V = V, by = d$h,
                         outputs = c("value","gradient","hessian","scores","diag_xvxt","curvature"))
        expect_true(tiles > 1L)
        expect_equal(z$value, sum(X^2))
        expect_equal(z$diag_xvxt, rowSums(X^2), check.attributes = FALSE)
        expect_equal(z$curvature, w)
        expect_equal(z$hessian, crossprod(X, w*X))
        expect_equal(z$gradient, drop(crossprod(X, eta - y)))
        expect_equal(z$scores, rowsum(X*(eta-y), d$h, reorder = FALSE), check.attributes = FALSE)
        a <- design_products(D, y = rhs, w = w, outputs = c("xty", "xtwx"))
        expect_equal(a$xtwx, z$hessian)
        expect_equal(a$xty, crossprod(X, rhs))
        obj <- design_products(D, b, row_kernel("gaussian", y), offset = off, outputs = c("gradient", "hessian"))
        expect_equal(obj$gradient, z$gradient)
        expect_equal(obj$hessian, crossprod(X))
    }
})

## Reusing active columns must not weight the RHS or change the order
## of additions. Scores use d1 even when the algebra has signed weights.
local({
    d <- data.frame(x = c(1, 1, 1, 2, 3), g = factor(c(2, 2, 2, 1, 3)),
                    h = factor(c(1, 1, 1, 2, 2)))
    P <- design_prepare(design_matrix(~ x*g + h, d))
    Y <- cbind(y = c(1e16, 1, -1e16, -3, 2), z = 1:5)
    w <- c(-1, 2, 0, 1, 3)
    a <- design_products(P, y = Y, w = w, outputs = c("xty", "xtwx"))
    b <- numeric(nrow(a$xtwx))
    callback <- function(eta, rows, order) list(d1 = Y[rows, 1L], d2 = w[rows])
    z <- design_products(P, b, callback, by = d$h, y = Y, w = w,
                         outputs = c("hessian", "scores", "gradient", "curvature", "xty", "xtwx"))
    expect_identical(a$xty, z$xty)
    expect_identical(a$xtwx, z$xtwx)
    expect_identical(a$xty[, 1L], design_products(P, y = Y[, 1L], w = w, outputs = c("xty", "xtwx"))$xty[, 1L])
    expect_identical(z$hessian, a$xtwx)
    expect_identical(z$scores, design_products(P, b, callback, by = d$h, outputs = "scores")$scores)
    expect_identical(z$gradient, a$xty[, 1L])
    expect_identical(z$curvature, w)
})
