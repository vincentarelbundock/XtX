if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
gram_diagonal <- XtX:::gram_diagonal
set.seed(427)
n <- 501L
x <- rnorm(n)
w <- rnorm(n)
y <- rnorm(n)
for (D in list(design_matrix(~ x + f, data.frame(x, f = factor(seq_len(n) %% 5L))),
               design_matrix(cbind(one = 1, x, y)))) {
    G <- crossprod(D, weights = w)
    d <- diag(G)
    expect_equal(design_fuse({diag(crossprod(D, weights = w))}), d)
    expect_equal(design_fuse({diag(crossprod(D, weights = w), names = FALSE)}), unname(d))
    expect_equal(design_fuse({diag(crossprod(D, D))}), diag(crossprod(D)))
    expect_equal(design_fuse({diag(t(D) %*% D)}), diag(crossprod(D)))
    expect_equal(design_fuse({sum(diag(crossprod(D, weights = w)))}), sum(d))
    expect_equal(design_fuse({
        A <- crossprod(D, weights = w)
        list(diag(A), A, A %*% rep(1, ncol(D)))
    }), list(d, G, G %*% rep(1, ncol(D))))
    expect_equal(design_fuse({
        A <- crossprod(D, weights = w)
        z <- design_compute(diag(A))
        list(z, A)
    }), list(d, G))
    expect_equal(design_fuse({
        A <- crossprod(D, weights = w)
        list(diag(A), gram_diagonal(D, weights = w), colSums(D), crossprod(D, y))
    }), list(d, d, colSums(D), crossprod(D, y)))
}
## Products with different operands still need ordinary subsetting.
E <- design_matrix(cbind(y, x))
expect_equal(design_fuse({diag(crossprod(D, E))}), diag(crossprod(D, E)))
expect_equal(design_fuse({diag(crossprod(D, weights = w*w))}), diag(crossprod(D, weights = w*w)))
expect_error(design_fuse({diag(crossprod(D, weights = 1:2))}))
