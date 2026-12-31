if (!at_home()) exit_file("at home only")
library(XtX)
previous_threads <- options(xtx.threads = 1L)

X <- design_matrix(~ wt + hp, mtcars)
b <- c(-1, 0.2, 0.005)
y <- mtcars$am
off <- seq(-0.1, 0.1, length.out = nrow(X))
eta <- X %*% b + off
m <- plogis(eta)
w <- m * (1 - m)
z <- eta + (y - m) / w
expected <- list(G = unname(crossprod(X, weights = w)), B = as.vector(crossprod(X, w * z)),
                 loss = sum(log1p(exp(eta)) - eta * y))
irls <- function(X, b, off, y) {
    eta <- drop(X %*% b) + off
    m <- plogis(eta)
    w <- m * (1 - m)
    z <- eta + (y - m) / w
    list(G = crossprod(X, w * X), B = crossprod(X, w * z), loss = sum(log1p(exp(eta)) - eta * y))
}
step <- design_prepare(irls, X, fixed = list(off = off, y = y))
expect_identical(design_explain(step)$reductions, c(G = "crossprod", B = "transpose", loss = "sum"))
expect_equal(step(b = b), expected)
Y <- matrix(y, ncol = 1L, dimnames = list(NULL, "response"))
weights <- as.vector(w)
expect_equal(crossprod(X, weights * Y), crossprod(as.matrix(X), weights * Y))
expect_error(step(b = cbind(b, b)))
expect_error(design_compile(function(X, b) list(v = sum(cos(drop(X %*% b))))), "Unsupported")
## Rejected arithmetic must still report the ordinary R error.
wrong_shape <- matrix(1, 2L, 2L)
expect_error(local({
    eta <- X %*% b
    list(crossprod(X, weights = eta), crossprod(X, eta * wrong_shape))
}), "non-conformable")

## Integer and logical responses stay in their original representation.
for (response in list(as.integer(y), y != 0)) {
    result <- design_prepare(function(X, b, response) {
        eta <- drop(X %*% b)
        m <- exp(eta)
        list(G = crossprod(X, X * m), score = crossprod(X, m * eta + (response - m)))
    }, X, fixed = list(response = response))(b = b)
    q <- X %*% b
    mu <- exp(q)
    expect_equal(result, list(G = unname(crossprod(X, weights = mu)), score = as.vector(crossprod(X, mu * q + (response - mu)))))
}

## Only scalar row scaling can broadcast an explicit scalar.
expect_error(local({ list(crossprod(X, weights = 1), crossprod(X, y)) }), "one value per row")

## Absolute and quantile losses share predictions with their gradients,
## without requesting or allocating a p by p matrix.
D <- design_matrix(~ wt + factor(cyl), mtcars)
beta <- numeric(ncol(D))
target <- mtcars$wt - mtcars$wt[1L]  # include a zero residual
residual <- as.vector(D %*% beta) - target
absolute <- function(X, b, target) {
    e <- drop(X %*% b) - target
    slope <- 1.0 * (0 < e) - (e < 0)
    list(gradient = crossprod(X, slope), value = sum(abs(e)), n = sum(1.0 * (e < 0)))
}
quantile_loss <- function(X, b, target) {
    e <- drop(X %*% b) - target
    slope <- 0.35 - (e < 0)
    list(gradient = crossprod(X, slope), value = sum(e * slope), n = sum(1.0 * (e < 0)))
}
for (fun in list(absolute, quantile_loss)) {
    slope <- if (identical(fun, absolute)) sign(residual) else 0.35 - (residual < 0)
    step <- design_prepare(fun, D, fixed = list(target = target))
    expect_equal(step(b = beta), list(gradient = as.vector(crossprod(D, slope)),
                                      value = sum(residual * slope), n = sum(residual < 0)))
}

## The ordinary product retains a coefficient column name.
beta <- matrix(seq_len(ncol(D)) / 10, dimnames = list(NULL, "k"))
expect_identical(colnames(D %*% beta), "k")
expect_identical(colnames(crossprod(D, exp(D %*% beta))), "k")
options(previous_threads)
