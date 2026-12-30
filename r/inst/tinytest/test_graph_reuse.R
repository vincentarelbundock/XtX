if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
D <- design_matrix(~wt * factor(cyl), mtcars)
y <- mtcars$mpg
w <- mtcars$hp
G <- crossprod(D)
expect_equal(design_fuse({
    list(gram_diagonal(D), crossprod(D), crossprod(D), crossprod(D))
}), list(diag(G), G, G, G))
for (X in list(D, design_matrix(as.matrix(D)), D[, c(3, 1, 2)], D[, 1, drop = FALSE])) {
    b <- seq_len(ncol(X))
    V <- diag(ncol(X))
    results <- function() {
        list(gram_diagonal(X, w), crossprod(X, w * X), crossprod(w * X, y),
             X %*% b, quadratic_diagonal(X, V), crossprod(X), gram_diagonal(X))
    }
    expect_equal(design_fuse({ results() }), results())
    expect_equal(design_fuse({
        a <- crossprod(X)
        beta <- solve(a, crossprod(X, y))
        list(X %*% beta, quadratic_diagonal(X, solve(a)))
    }), list(X %*% solve(crossprod(X), crossprod(X, y)), quadratic_diagonal(X, solve(crossprod(X)))))
}
