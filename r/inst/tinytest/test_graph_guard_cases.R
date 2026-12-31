if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(72)
X <- matrix(rnorm(160), 20)
D <- design_matrix(X)
b <- seq_len(ncol(X)) / 9
y <- setNames(rnorm(20), letters[1:20])
Y <- matrix(y, 20, dimnames = list(NULL, "response"))

## A requested rectangle can be a slice of the transposed row answers.
G <- crossprod(D)
expect_equal(design_fuse({
    A <- crossprod(D)
    list(A[1:2, ], A[1:2, 2:4])
}), list(G[1:2, ], G[1:2, 2:4]))

## Returning a named register or a labelled response must preserve its axes.
m <- plogis(drop(D %*% b))
r <- y - m
expect_equal(design_fuse({
    mu <- plogis(drop(D %*% b))
    e <- y - mu
    list(e, crossprod(D, e), crossprod(D, weights = mu))
}), list(r, crossprod(D, r), crossprod(D, weights = m)))
expect_equal(design_fuse({
    e <- Y - X %*% b
    list(crossprod(X, e), diag(crossprod(X)))
}), list(crossprod(X, Y - X %*% b), diag(crossprod(X))))

## Only the last worker encounters a nonfinite intermediate.
old <- options(xtx.threads = 4L)
n <- 70000L
x <- seq(0, 1, length.out = n)
x[n] <- -1
D <- design_matrix(cbind(one = 1, x = x))
b <- c(0.5, 1)
y <- cos(seq_len(n))
e <- suppressWarnings(log(drop(D %*% b)))
got <- suppressWarnings(design_fuse({
    u <- log(drop(D %*% b))
    list(crossprod(D, y - u), colSums(D))
}))
options(old)
expect_equal(got, list(crossprod(D, y - e), colSums(D)))
