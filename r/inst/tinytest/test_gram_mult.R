if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(519)
d <- data.frame(x = rnorm(400), g = gl(20, 20), h = gl(10, 40))
D <- design_matrix(~ x * g + h, d)
v <- rnorm(ncol(D))
w <- runif(nrow(D))
expect_equal(XtX:::design_blocks(D), list(list(base = 1L, columns = 3:21),
                                    list(base = 1L, columns = 22:30),
                                    list(base = 2L, columns = 31:49)))
expect_equal(XtX:::design_blocks(design_matrix(~ g, d, contrasts.arg = list(g = "contr.sum"))), list())
expect_equal(XtX:::design_blocks(design_matrix(~ 0 + g, d)), list())
for (A in list(D, w * D, D - w * D, D[, c(1, 3, 7)], as.matrix(D))) {
    X <- as.matrix(A)
    b <- v[seq_len(ncol(X))]
    expect_equal(gram_operator(A)$mult(b), drop(crossprod(X, X %*% b)))
    expect_equal(gram_operator(A, w)$mult(b), drop(crossprod(X, w * drop(X %*% b))))
}
expect_error(gram_operator(D)$mult(v[-1]))
expect_error(gram_operator(D, w[-1])$mult(v))
expect_error(gram_operator(D)$mult(v * Inf))
local({
    old <- options(xtx.threads = 3L)
    on.exit(options(old))
    D <- design_matrix(~ x * g + h, d[rep(seq_len(nrow(d)), 100), ])
    expect_equal(gram_operator(D, rep(w, 100))$mult(v), 100 * gram_operator(design_matrix(~ x * g + h, d), w)$mult(v))
})

# Raw products, materialized state, and captured methods agree, including
# when signed weights make the Gram indefinite.
for (A in list(D, as.matrix(D), design_matrix(~ x, d), D[, c(1, 3, 4)])) {
    M <- as.matrix(A)
    p <- ncol(M)
    B <- cbind(a = rnorm(p), b = rnorm(p))
    s <- w - 0.6
    pen <- seq_len(p) / p
    H <- crossprod(M, s * M) + diag(pen)
    op <- gram_operator(A, s, pen)
    before <- unserialize(serialize(op, NULL))
    multiply <- op[["mult"]]
    expect_equal(multiply(B), H %*% B)
    expect_equal(op$diagonal, diag(H))
    expect_equal(multiply(B), H %*% B)
    expect_equal(before$mult(B), H %*% B)
    expect_equal(before$diagonal, diag(H))
    expect_error(op$precondition(B))
    prepared <- gram_operator(design_prepare(A), s, pen, rhs = w)
    expect_equal(prepared$mult(B), H %*% B)
    expect_equal(prepared$transpose, drop(crossprod(M, w)))
    expect_equal(prepared$diagonal, diag(H))
}
expect_error(gram_operator(D, rep(Inf, nrow(D))))
expect_error(gram_operator(D, rep(NA_real_, nrow(D))))
expect_error(gram_operator(D, matrix(w)))
expect_error(gram_operator(D, ridge = -1))
expect_error(gram_operator(D, blocks = NA))
