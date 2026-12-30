if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(519)
d <- data.frame(x = rnorm(400), g = gl(20, 20), h = gl(10, 40))
D <- design_matrix(~ x * g + h, d)
v <- rnorm(ncol(D))
w <- runif(nrow(D))
# The diagonal preconditioner eliminates from each block of indicators the
# column that they partition: per block, the inverse for these columns.
local({
    A <- gram_operator(D, w, cells = FALSE)
    expect_false(A$compact)
    H <- crossprod(as.matrix(D), w * as.matrix(D))
    P <- diag(1 / diag(H))
    for (b in list(c(1, 3:21), c(1, 22:30), c(2, 31:49))) {
        k <- H[b, b]
        k[-1, -1] <- diag(diag(k)[-1])
        P[b, b] <- P[b, b] + solve(k) - diag(1 / diag(k))
    }
    ## (the blocks of the intercept are eliminated one after the other)
    Z <- unname(A$precondition(diag(ncol(D))))
    i <- c(2, 31:49)
    expect_equal(Z[i, i], P[i, i])
    expect_equal(Z, t(Z))
    expect_true(min(eigen(Z, TRUE)$values) > 0)
    for (f in list(D, design_matrix(~ g, d, contrasts.arg = list(g = "contr.sum")), design_matrix(~ 0 + g, d))) {
        B <- gram_operator(f, w, blocks = FALSE)
        expect_equal(B$precondition(rep(1, ncol(f))), 1 / B$diagonal)
        if (!identical(f, D)) expect_equal(gram_operator(f, w)$precondition(rep(1, ncol(f))), 1 / B$diagonal)
    }
})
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
    prepared <- gram_operator(A, s, pen, rhs = w)
    expect_equal(prepared$mult(B), H %*% B)
    expect_equal(prepared$transpose, drop(crossprod(M, w)))
    expect_equal(prepared$diagonal, diag(H))
}
expect_error(gram_operator(D, rep(Inf, nrow(D))))
expect_error(gram_operator(D, rep(NA_real_, nrow(D))))
expect_error(gram_operator(D, matrix(w)))
expect_error(gram_operator(D, ridge = -1))
expect_error(gram_operator(D, blocks = NA))

# With signed weights, a sum by cell can overflow when the diagonal does not:
# the products read the rows.
local({
    s <- rep(c(1, -1), 200)
    D <- design_matrix(~ z * g, data.frame(z = s, g = gl(2, 200)))
    A <- gram_operator(D, 1e307 * s)
    expect_false(A$compact)
    expect_equal(unname(A$diagonal), numeric(4))
    expect_true(gram_operator(D, 1e300 * s)$compact)
    expect_equal(gram_operator(D, 1e300 * s)$mult(1:4), 1e300 * drop(crossprod(as.matrix(D), s * (as.matrix(D) %*% 1:4))))
})
