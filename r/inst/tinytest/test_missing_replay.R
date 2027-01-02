## One missing or infinite value. Cells that it reaches, also through the
## zeros of a factor, are those of base R on the model matrix, and NA stays
## apart from NaN. The other cells stay finite.
set.seed(48103)
same <- function(actual, expected, info) {
    actual <- unname(as.matrix(actual))
    expected <- unname(as.matrix(expected))
    attributes(actual) <- attributes(actual)["dim"]
    attributes(expected) <- attributes(expected)["dim"]
    na <- function(v) is.na(v) & !is.nan(v)
    expect_identical(is.nan(actual), is.nan(expected), info = info)
    expect_identical(na(actual), na(expected), info = info)
    expect_equal(actual, expected, tolerance = 1e-12, info = info)
}
old <- options(xtx.threads = 1L)
for (threads in c(1L, 4L)) for (value in c(NaN, NA, Inf)) {
    options(xtx.threads = threads)
    n <- 60L
    d <- data.frame(x = rnorm(n), z = rnorm(n), f = factor(sample.int(9L, n, TRUE), 1:9), g = factor(sample.int(3L, n, TRUE), 1:3))
    u <- rnorm(n)
    by <- sample.int(4L, n, TRUE)
    hurt <- d
    hurt$x[7L] <- value
    v <- replace(u, 11L, value)
    for (f in list(~x + z + f, ~x * f + g, ~x * z + f:z)) {
        info <- paste(deparse(f), value, threads)
        X <- design_matrix(f, hurt, na.action = na.pass)
        M <- model.matrix(f, model.frame(f, hurt, na.action = na.pass))
        same(crossprod(X, u), base::crossprod(M, u), info)
        same(crossprod(X), base::crossprod(M), info)
        same(colSums(X), base::colSums(M), info)
        same(rowsum(X, by), base::rowsum(M, by), info)
        Y <- design_matrix(f, d)
        N <- model.matrix(f, d)
        same(crossprod(Y, v), base::crossprod(N, v), info)
        same(crossprod(Y, v * Y), base::crossprod(N, v * N), info)
        same(crossprod(Y, cbind(u, v)), base::crossprod(N, cbind(u, v)), info)
    }
}

## Two kinds of missing values: the first row decides.
d <- data.frame(x = c(1, 2, 3, 4), f = factor(c("a", "b", "a", "b")))
X <- design_matrix(~x + f, d)
M <- model.matrix(~x + f, d)
for (v in list(c(1, NA, NaN, 4), c(1, NaN, NA, 4), c(Inf, NA, 1, 1), c(Inf, 1, -Inf, 1)))
    same(crossprod(X, v), base::crossprod(M, v), paste(v, collapse = " "))

## A finite total overflows against an infinite value: all rows are needed.
d <- data.frame(x = c(1e308, 1e308, -Inf, 1, 1, 1, 1))
X <- design_matrix(~x, d, na.action = na.pass)
same(colSums(X), base::colSums(model.matrix(~x, d)), "overflow")

## The groups that the missing value does not reach keep their sums. The
## weighted product before leaves other numbers in the working memory.
for (i in 1:20) {
    n <- 60L
    d <- data.frame(x = replace(rnorm(n), sample.int(n, 1L), NaN), z = rnorm(n))
    by <- sample.int(3L, n, TRUE)
    X <- design_matrix(~x + z, d, na.action = na.pass)
    M <- model.matrix(~x + z, model.frame(~x + z, d, na.action = na.pass))
    crossprod(X[, 3L], rnorm(n) * X[, 3L])
    crossprod(X, rnorm(n) * X)
    same(rowsum(X[, 2L], by), base::rowsum(M[, 2L], by), paste("one column", i))
}
options(old)
