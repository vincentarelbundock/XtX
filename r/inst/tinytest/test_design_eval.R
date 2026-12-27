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
         gradient = if (order > 0) w[rows] * r,
         hessian = if (order == 2) w[rows])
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
    a <- design_eval(A, b, F, offset = off, outputs = c("value", "gradient", "info", "eta"))
    expect_equal(a$value, ref$value)
    expect_equal(a$eta, e, check.attributes = FALSE)
    expect_equal(a$gradient, drop(crossprod(X, ref$gradient)))
    expect_equal(a$info, crossprod(X, X*w))
    expect_equal(design_eval(A, b, F, outputs = "value", offset = off), a["value"])
    expect_equal(design_eval(A, b, F, outputs = c("value", "gradient"), offset = off), a[c("value","gradient")])
    expect_equal(gram_operator(A, w)$mult(b), drop(crossprod(X, w*drop(X%*%b))))
}
calls <- 0L
count <- function(eta, rows, order) {
    calls <<- calls + 1L
    F(eta, rows, order)
}
invisible(design_eval(D, 1:3, count))
expect_true(calls > 1L)
expect_error(design_eval(D, 1:3, function(...) list(value = 0)))
expect_error(design_eval(D, 1:3, function(...) stop("callback failed")), "callback failed")
expect_error(design_eval(D, 1:3, F, outputs = "unknown"))
expect_error(design_eval(D, 1:3, F, offset = 1))
expect_error(design_eval(D, 1:2, F))
expect_error(design_eval(D, 1:3, function(...) list(value = Inf), outputs = "value"))

## Preserve formula order under cancellation in both group layouts.
d <- data.frame(x = c(1, 1), g = factor(c("a", "b")))
for (f in list(~ x*g, ~ g*x)) {
    D <- design_matrix(f, d)
    b <- c(1e16, -1e16, 1, 0)
    ref <- if (colnames(D)[2L] == "x") c(0, 1) else c(1e16, 1)
    a <- design_eval(D, b, function(e, rows, order)
        list(value = sum(e), gradient = e, hessian = rep(1, length(e))), outputs = c("value", "gradient", "info", "eta"))
    expect_equal(a$eta, ref, check.attributes = FALSE)
    expect_equal(drop(D %*% b), ref, check.attributes = FALSE)
    expect_equal(gram_operator(D)$mult(b), drop(crossprod(model.matrix(f, d), ref)))
    expect_equal(a$gradient, gram_operator(D)$mult(b))
}
