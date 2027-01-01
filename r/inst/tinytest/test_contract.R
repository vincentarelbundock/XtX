## Transpose products, predictions and quadratic diagonals
## against the dense matrix, for several contrasts, weights and K > 1.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
set.seed(21)
n <- 2500
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    f1 = factor(sample(letters[1:6], n, TRUE)),
    f2 = factor(sample(LETTERS[1:4], n, TRUE)),
    f3 = factor(sample(c("u", "v", "w"), n, TRUE))
)
forms <- list(
    y ~ x + z,
    y ~ f1,
    y ~ 0 + f1,
    y ~ x * f1 + f2,
    y ~ x * z * f1,
    y ~ f1:f2:f3 + x,
    y ~ poly(x, 3) * f1 + z:f2,
    y ~ f1 * f2 * f3 + poly(z, 2):f1
)
close_rel <- function(a, b) max(abs(a - b) / (1 + abs(b))) < 1e-11
w <- runif(n, 0.5, 2)
g <- sample(7L, n, TRUE)
op <- options(xtx.dedup = FALSE, xtx.threads = 1L)
for (contr in c("contr.treatment", "contr.sum", "contr.helmert")) {
    oc <- options(contrasts = c(contr, "contr.poly"))
    for (f in forms) {
        D <- design_matrix(f, d)
        X <- unname(model.matrix(f, d))
        p <- ncol(X)
        Y1 <- rnorm(n)
        Y3 <- matrix(rnorm(3 * n), n)
        B <- matrix(rnorm(2 * p), p)
        V <- matrix(rnorm(p * p), p)
        ## X'Y: a vector, K = 3, and the column sums
        expect_true(close_rel(crossprod(D, Y1), crossprod(X, Y1)))
        expect_true(close_rel(crossprod(D, Y3), crossprod(X, Y3)))
        expect_true(close_rel(colSums(D), colSums(X)))
        ## X B, and with no column of B
        expect_true(close_rel(D %*% B, X %*% B))
        expect_equal(dim(D %*% B[, integer(), drop = FALSE]), c(n, 0L))
        ## Nonsymmetric V exercises both directions of each interaction.
        expect_true(close_rel(quadratic_diagonal(D, V), rowSums((X %*% V) * X)))
        ## grouped sums, unweighted and weighted
        for (ww in list(NULL, w)) {
            S <- unname(design_statistic(D, "sum", by = g, weights = ww))
            Xw <- if (is.null(ww)) X else ww * X
            expect_true(close_rel(S, unname(rowsum(Xw, g))))
        }
    }
    options(oc)
}

## Wide and narrow treatment designs have only a few active columns.
dw <- data.frame(y = rnorm(n), a = factor(sample(300, n, TRUE)), b = factor(sample(5, n, TRUE)))
for (fo in list(y ~ a + b, y ~ b)) {
    X <- model.matrix(fo, dw)
    expect_identical(quadratic_diagonal(design_matrix(fo, dw), diag(ncol(X))), unname(rowSums(X^2)))
}

## threads: the same bits for a given number
f <- y ~ poly(x, 3) * f1 + z:f2 + f3
D <- design_matrix(f, d)
Y <- matrix(rnorm(2 * n), n)
options(xtx.threads = 2L)
a <- crossprod(D, Y)
b <- crossprod(D, Y)
expect_identical(a, b)
options(op)
