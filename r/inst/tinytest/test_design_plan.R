if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
gram_diagonal <- XtX:::gram_diagonal
set.seed(922)
n <- 12527
d <- data.frame(x = rnorm(n), g = factor(sample(1:6, n, TRUE)), f = factor(sample(1:6, n, TRUE)))
w <- runif(n)
w[seq(1,n,10)] <- 0
Y <- cbind(y = rnorm(n), z = runif(n))
by <- sample(letters[1:13], n, TRUE)
D <- design_matrix(~ x*g, d)
for (A in list(D, design_matrix(~ g*x, d), design_matrix(~g, d),
               design_matrix(~x + g + x:f, d), design_matrix(~g + f*x, d),
               design_matrix(~g*x, d, contrasts.arg = list(g = "contr.sum")),
               design_matrix(~poly(x, 3), d), design_matrix(~x, d),
               as.matrix(D), w*D, D[, 1:3], matrix(seq_len(3L), n, 3L, byrow = TRUE,
                   dimnames = list(NULL, letters[1:3])))) {
    X <- as.matrix(A)
    p <- ncol(X)
    b <- rnorm(p)
    H <- crossprod(X, w * X)
    Z <- design_fuse({
        list(xty = crossprod(A, Y), xtwx = crossprod(A, w * A), diag_xtwx = gram_diagonal(A, w),
             scores = design_statistic(A, "sum", by = by, weights = Y[, 1L]))
    })
    expect_equal(Z$xtwx, H)
    expect_equal(Z$xty, crossprod(X, Y))
    expect_equal(Z$diag_xtwx, diag(H))
    expect_equal(Z$scores, rowsum(X * Y[, 1L], by))
    expect_equal(gram_diagonal(A), diag(crossprod(X)))
    ridge <- runif(p)
    op <- gram_operator(A, w, ridge, rhs = Y[,1L])
    expect_equal(op$transpose, drop(crossprod(X, Y[,1L])))
    expect_equal(op$diagonal, diag(H) + ridge)
    expect_equal(op$mult(b), drop(H %*% b) + ridge*b)
    expect_equal(gram_operator(A,w,ridge,FALSE)$precondition(b), b / (diag(H) + ridge))
    expect_equal(gram_operator(A)$mult(b), drop(crossprod(X, X %*% b)))
}
expect_true(gram_operator(D)$compact)
expect_true(gram_operator(design_matrix(~g,d))$compact)
expect_false(gram_operator(design_matrix(~x + g + x:f, d))$compact)
expect_true(gram_operator(design_matrix(~x + g + f, d))$compact)
P <- unserialize(serialize(gram_operator(D), NULL))
expect_equal(P$mult(rep(1,ncol(D))), gram_operator(D)$mult(rep(1,ncol(D))))
expect_error(gram_operator(matrix(Inf), rhs = 1))
expect_error(gram_operator(D, -w)$precondition(numeric(ncol(D))))
expect_error(gram_operator(D, w, -1))
expect_error(P$mult(1))
expect_error(gram_operator(D, rhs = Y[-1, 1L]))
expect_error(gram_operator(D, w[-1]))
for (form in list(~ g, ~ g*x, ~ x*g)) {
    A <- design_matrix(form, d)
    ridge <- runif(ncol(A))
    v <- rnorm(ncol(A))
    op <- gram_operator(A, w, ridge)
    expect_equal(op$precondition(v), solve(crossprod(A, weights = w) + diag(ridge), v))
    expect_equal(op$mult(op$precondition(v)), setNames(v, colnames(A)))
}
singular <- gram_operator(D, numeric(n))
expect_equal(singular$mult(rep(1,ncol(D))), setNames(numeric(ncol(D)),colnames(D)))
expect_true(all(is.finite(singular$precondition(rep(1,ncol(D))))))
expect_error(gram_operator(design_matrix(~ x, d, output = "plan")))
