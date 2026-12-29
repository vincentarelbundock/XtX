if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
set.seed(603)
n <- 18000L
d <- data.frame(
    a = factor(sample.int(36, n, TRUE)),
    b = factor(sample.int(32, n, TRUE)),
    h = factor(sample.int(34, n, TRUE)),
    x = rnorm(n),
    z = rnorm(n)
)
d$b <- relevel(d$b, "7")
for (form in list(~ a + b + h, ~ a * x + b + h + z, ~ (a + b + h) * (x + z), ~ poly(x, 2) * (b + a + h))) {
    X <- design_matrix(form, d)
    plan <- XtX:::xtx_execution_plan(X)
    M <- as.matrix(X)
    p <- ncol(M)
    Y <- cbind(x = d$x, z = d$z)
    B <- crossprod(M, Y)
    for (penalty in list(rep(0, p), runif(p, .1, .5))) {
        w <- runif(n)
        w[1:30] <- 0
        A <- gram_operator(plan, w, penalty, rhs = Y)
        H <- crossprod(M, w * M) + diag(penalty)
        expect_true(A$compact && is.null(A$cells))
        expect_equal(A$mult(B), H %*% B)
        expect_equal(A$diagonal, diag(H))
        expect_equal(A$transpose, B)
    }
}
# A zero-weight first evaluation must preserve every structural entry.
# Subsequent updates must leave the earlier operator and its penalty intact.
D <- design_matrix(~ (a + b + h) * x + z, d)
P <- XtX:::xtx_execution_plan(D)
M <- as.matrix(D)
V <- matrix(rnorm(ncol(M) * 3L), ncol(M))
A <- gram_operator(P, numeric(n), ridge = 1)
expect_true(A$compact && is.null(A$cells))
expect_equal(unname(A$mult(V)), V)
w <- runif(n)
B <- gram_operator(P, w)
expect_equal(B$mult(V), crossprod(M, w * (M %*% V)))
expect_equal(unname(A$mult(V)), V)
Q <- unserialize(serialize(P, NULL))
expect_equal(gram_operator(Q)$mult(V), crossprod(M, M %*% V))
expect_equal(B$mult(V), crossprod(M, w * (M %*% V)))
