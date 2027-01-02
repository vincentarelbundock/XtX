if (!at_home()) exit_file("at home only")
library(XtX)
x <- seq(-4, 4, length.out = 257)
D <- design_matrix(~ x, data.frame(x))
coef <- c(0.1, -0.75)
eta <- D %*% coef
expect_equal(expm1(log1p(abs(D %*% coef))), abs(eta))
expect_error(local({
    plogis <- function(q) 2 * q
    design_compile(function(X, b) list(v = sum(plogis(drop(X %*% b)))))
}), "Masked")
expect_equal(local({
    plogis <- function(q) stop("unused")
    design_prepare(function(X, b) list(v = sum(drop(X %*% b))), D)(b = coef)$v
}), sum(eta))

## Solves consume only the small outputs.
y <- as.double(x > 0)
irls <- function(X, b, y) {
    q <- as.vector(X %*% b)
    p <- plogis(q)
    w <- p * (1 - p)
    list(A = crossprod(X, X * w), rhs = crossprod(X, w * q + (y - p)))
}
ref <- irls(as.matrix(D), coef, y)
bind <- design_compile(irls, fixed = "y")
for (X in list(D, design_matrix(as.matrix(D)))) {
    step <- bind(X, list(y = y))
    fit <- step(b = coef)
    expect_equal(fit$A, unname(ref$A))
    expect_equal(fit$rhs, as.vector(ref$rhs))
    expect_equal(solve(fit$A, fit$rhs), as.vector(solve(ref$A, ref$rhs)))
    expect_identical(fit, step(b = coef))
}
inverse_link <- function(x, inverse) inverse(x)
expect_error(design_compile(function(X, b) list(v = sum(inverse_link(drop(X %*% b), plogis)))), "Unsupported")
