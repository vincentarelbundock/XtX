if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(890)
n <- 2400L
d <- data.frame(x = rnorm(n), z = rnorm(n), g = gl(6, 80, n), h = gl(4, 20, n))
w <- runif(n)
w[1:10] <- 0
Y <- cbind(left = d$x, right = d$z, sum = d$x + d$z)
D <- design_matrix(~ g*h*x + z, d)
inputs <- list(D, design_matrix(~ x + z, d), design_matrix(~ x*(g+h), d),
               design_matrix(~ x*g, d), design_matrix(~ 1, d), as.matrix(D),
               design_matrix(~ x*g, d, contrasts.arg = list(g = "contr.sum")),
               w * D, D[, c(1, 2, 7)], design_prepare(D, cells = FALSE))
for (X in inputs) {
    plan <- design_prepare(X)
    M <- as.matrix(plan$x)
    p <- ncol(M)
    V <- matrix(rnorm(p*3), p, dimnames = list(NULL, colnames(Y)))
    ridge <- runif(p)
    G <- crossprod(M, w*M)
    for (j in list(1L, 1:3)) {
        v <- V[, j, drop = FALSE]
        y <- Y[, j, drop = FALSE]
        A <- gram_operator(plan, w, ridge, rhs = y)
        expect_equal(A$transpose, crossprod(M, y))
        expect_equal(A$mult(v), G %*% v + ridge*v)
        expect_equal(A$precondition(v), do.call(cbind, lapply(as.data.frame(v), A$precondition)))
        expect_equal(gram_operator(plan$x, w)$mult(v), G %*% v)
        expect_equal(gram_operator(plan, w, ridge, blocks = FALSE)$precondition(v),
                     structure(v/(diag(G)+ridge), dimnames = list(colnames(M), colnames(v))))
        expect_identical(dimnames(A$mult(v)), list(colnames(M), colnames(v)))
    }
    expect_equal(gram_operator(plan$x)$mult(V), crossprod(M, M %*% V))
    expect_equal(gram_operator(plan, rhs = Y)$transpose, crossprod(M, Y))
}
# Solve several weighted regressions using just the public operator.
X <- as.matrix(D)
op <- gram_operator(D, w, rhs = w*Y)
B <- op$precondition(op$transpose)
expect_equal(B, solve(crossprod(X, w*X), crossprod(X, w*Y)), tolerance = 1e-8)
expect_equal(op$mult(B), op$transpose)
expect_identical(dim(op$mult(B[, 1, drop = FALSE])), c(ncol(X), 1L))
expect_true(is.null(dim(op$mult(B[, 1]))))
expect_true(is.null(dim(op$precondition(B[, 1]))))
expect_true(is.null(dim(gram_operator(D, w, rhs = Y[, 1])$transpose)))
for (bad in list(matrix(0, ncol(X)-1L, 2), matrix(0, ncol(X), 0),
                 matrix(NaN, ncol(X), 1), array(1, c(ncol(X), 1L, 1L)))) {
    expect_error(op$mult(bad))
    expect_error(op$precondition(bad))
    expect_error(gram_operator(D)$mult(bad))
}
expect_error(gram_operator(D, rhs = Y[-1, ]))
expect_error(gram_operator(D, rhs = Y * Inf))
expect_error(gram_operator(D, weights = Y))
I <- matrix(1:24, 6L, 4L)
V <- matrix(1:12, 4L)
expect_equal(gram_operator(I)$mult(V), crossprod(I, I%*%V))
local({
    old <- options(xtx.threads = 3L)
    on.exit(options(old))
    chunk <- XtX:::xtx_min_chunk_rows(64)
    on.exit(XtX:::xtx_min_chunk_rows(chunk), add = TRUE)
    S <- design_matrix(~ g*h*x, d)
    v <- matrix(rnorm(ncol(S)*4), ncol(S))
    expect_equal(gram_operator(S)$mult(v), crossprod(S)%*%v, tolerance = 1e-8)
})
