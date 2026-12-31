if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(55291)
n <- 4103L
d <- data.frame(
    x = rnorm(n), f = factor(sample.int(7, n, TRUE)),
    g = factor(sample.int(3, n, TRUE)), h = factor(sample.int(5, n, TRUE))
)
for (formula in list(~ x * f, ~ x * f * g, ~ f:g + g:h, ~ f:g + h:f + g:h)) {
    D <- design_matrix(formula, d)
    X <- model.matrix(formula, d)
    p <- ncol(X)
    V <- matrix(rnorm(p * p), p)
    b <- rnorm(p)
    expected <- unname(rowSums((X %*% V) * X))
    expect_equal(XtX:::quadratic_diagonal(D, V), expected)
    st <- XtX:::xtx_struct_single(XtX:::as_jac(D))$design
    for (threads in c(1L, 4L)) {
        out <- .Call(XtX:::C_xtx_contract_predict, st, b, V, 1e8, threads, FALSE)
        expect_equal(out$xb, as.vector(X %*% b))
        expect_equal(out$diag_xvxt, expected)
    }
}

## The existing feasibility cap still allows room for explicit contrasts.
D <- design_matrix(~ x * f, d)
st <- XtX:::xtx_struct_single(XtX:::as_jac(D))$design
L <- nlevels(d$f)
cap <- 2 * L * (L - 1 + 3) + L * L
V <- diag(ncol(D))
expect_null(XtX:::xtx_struct_quad(st, V, cap - 1))
expect_equal(XtX:::xtx_struct_quad(st, V, cap), unname(rowSums(as.matrix(D)^2)))

## A positive definite covariance can lose a unit when folded.
D <- design_matrix(~ f + x, data.frame(f = factor(rep(letters, 4)), x = 1))
V <- diag(ncol(D))
V[1:2, 1:2] <- c(1e16, -1e16, -1e16, 1e16 + 2)
b <- rep(1, ncol(D))
expected <- diag(D %*% V %*% t(D))
expect_true(any(expected == 3))
tables <- .Call(XtX:::C_xtx_contract_predict, D, b, V, 1e6, 4L, TRUE)
expect_equal(tables$diag_xvxt, expected)
expect_equal(design_fuse({diag(D %*% V %*% t(D))}), expected)
