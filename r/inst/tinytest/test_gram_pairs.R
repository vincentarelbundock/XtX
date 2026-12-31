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
    M <- as.matrix(X)
    p <- ncol(M)
    Y <- cbind(x = d$x, z = d$z)
    B <- crossprod(M, Y)
    for (penalty in list(rep(0, p), runif(p, .1, .5))) {
        w <- runif(n)
        w[1:30] <- 0
        A <- gram_operator(X, w, penalty, rhs = Y)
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
M <- as.matrix(D)
V <- matrix(rnorm(ncol(M) * 3L), ncol(M))
A <- gram_operator(D, numeric(n), ridge = 1)
expect_true(A$compact && is.null(A$cells))
expect_equal(unname(A$mult(V)), V)
w <- runif(n)
B <- gram_operator(D, w)
expect_equal(B$mult(V), crossprod(M, w * (M %*% V)))
expect_equal(unname(A$mult(V)), V)
Q <- unserialize(serialize(D, NULL))
expect_equal(gram_operator(Q)$mult(V), crossprod(M, M %*% V))
expect_equal(B$mult(V), crossprod(M, w * (M %*% V)))

# The same level grid can be represented by a sparse triangle for
# additive terms. Crossed terms need the joint cells.
local({
    grid <- expand.grid(a = factor(1:40), b = factor(1:30))
    for (n in c(2400L, 1700L)) {
        d <- grid[rep_len(seq_len(nrow(grid)), n), ]
        additive <- n == 2400L
        D <- design_matrix(if (additive) ~ a + b else ~ a * b, d)
        M <- as.matrix(D)
        v <- matrix(rnorm(ncol(D) * 2L), ncol(D))
        y <- rnorm(n)
        for (w in list(runif(n), rnorm(n))) {
            op <- gram_operator(D, w, ridge = .1, rhs = y)
            expect_true(op$compact)
            if (additive) expect_null(op$cells) else expect_equal(op$cells, nrow(grid))
            expect_equal(op$mult(v), crossprod(M, w * (M %*% v)) + .1 * v)
            expect_equal(op$transpose, drop(crossprod(M, y)))
            expect_equal(op$diagonal, colSums(w * M^2) + .1)
        }
    }
})
