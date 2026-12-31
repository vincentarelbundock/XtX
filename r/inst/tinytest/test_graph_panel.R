if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
gram_diagonal <- XtX:::gram_diagonal
set.seed(721)
n <- 70003L
x <- rnorm(n)
i <- sample(1:5, n, TRUE)
w <- rnorm(n)
y <- matrix(rnorm(n), dimnames = list(NULL, "response"))
b <- matrix(rnorm(4), dimnames = list(NULL, "fit"))
run <- function(D) design_fuse({
    fit <- D %*% b
    e <- y - fit
    z <- list(fit, crossprod(D, w * e), sum(e * e), gram_diagonal(D, weights = w), colSums(D), crossprod(D, i))
    report <- design_explain(z, analyze = TRUE)
    list(z, report$optimizations)
})
old <- options(xtx.graph_tiles = TRUE, xtx.threads = 1L)
for (D in list(design_matrix(~ x * i, data.frame(x, i)), design_matrix(cbind(one = 1, x, i, xi = x*i)))) {
    fit <- D %*% b
    e <- y - fit
    ref <- list(fit, crossprod(D, w * e), sum(e * e), gram_diagonal(D, weights = w), colSums(D), crossprod(D, i))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        got <- run(D)
        expect_true("tiled row expressions" %in% got[[2L]])
        expect_equal(got[[1L]], ref)
    }
    options(xtx.graph_tiles = FALSE)
    expect_equal(run(D)[[1L]], ref)
    options(xtx.graph_tiles = TRUE)
}
for (scale in c(1, 1e150)) {
    D <- design_matrix(cbind(x, i) * scale)
    got <- design_fuse({
        z <- list(colSums(D), gram_diagonal(D))
        report <- design_explain(z, analyze = TRUE)
        list(z, report$optimizations)
    })
    expect_identical("tiled row expressions" %in% got[[2L]], scale == 1)
    expect_equal(got[[1L]], list(colSums(D), gram_diagonal(D)))
}
options(old)

## A missing integer late in a panel must discard every partial output.
D <- design_matrix(~ x + i, data.frame(x, i))
i[n] <- NA_integer_
got <- design_fuse({
    z <- list(colSums(D), crossprod(D, i))
    report <- design_explain(z, analyze = TRUE)
    list(z, report$optimizations)
})
expect_false("tiled row expressions" %in% got[[2L]])
expect_equal(got[[1L]], list(colSums(D), crossprod(D, i)))

## A derived response must retain the same missing observations on retry.
b <- rep(1, ncol(D))
w <- rep(1, n)
got <- design_fuse({
    list(crossprod(D, i - D %*% b), colSums(D), gram_diagonal(D, weights = w))
})
expect_equal(got, list(crossprod(D, i - D %*% b), colSums(D), gram_diagonal(D, weights = w)))

## A derived register feeding several products retains the stricter
## product bounds, even if another consumer multiplies it by zero.
D <- design_matrix(matrix(as.double(0:201) / 10, nrow = 101L))
b <- c(1, 1)
for (s in c(1, 1e102)) {
    y <- (0:100) * s
    got <- design_fuse({
        e <- y - D %*% b
        z <- list(crossprod(D, e), gram_diagonal(D, weights = e), colSums(D), sum(e * 0))
        report <- design_explain(z, analyze = TRUE)
        list(z, report$optimizations)
    })
    expect_identical("tiled row expressions" %in% got[[2L]], s == 1)
    e <- y - D %*% b
    expect_equal(got[[1L]], list(crossprod(D, e), gram_diagonal(D, weights = e), colSums(D), sum(e * 0)))
}
