## Intermediate products of a scale, a weight and a design column can be
## out of range even when the requested product is ordinary.
if (!at_home() || !requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("requires DuckDB at home")
}
library(XtX)
source("helpers.R")
con <- test_con()

DBI::dbWriteTable(con, "wide", data.frame(x = rep(1e200, 2), z = 1e-200, w = 1e-200))
DBI::dbWriteTable(con, "large", data.frame(z = rep(0.01, 3), x = 1.5, w = 4.3e307))
X <- design_matrix(~ 0 + x, con, table = "wide")
Z <- design_matrix(~ 0 + z, con, table = "wide")
expect_equal(as.numeric(crossprod("z" * X)), 2)
expect_equal(as.numeric(crossprod("x" * Z)), 2)
expect_equal(as.numeric(crossprod("z" * X, ("z" * X) * "w")) / 1e-200, 2)
expect_identical(crossprod("z" * X, ("z" * X) * "w"), crossprod("z" * X, "w" * ("z" * X)))
expect_identical(crossprod("z" * X, ("z" * X) * "w"), crossprod("w" * ("z" * X), "z" * X))
expect_equal(as.numeric(gram_diagonal("z" * X)), 2)
expect_equal(as.numeric(gram_diagonal("x" * Z)), 2)
expect_equal(as.numeric(gram_diagonal(X, weights = "w")) / 1e200, 2)
expect_equal(as.numeric(gram_diagonal("z" * X, weights = "w")) / 1e-200, 2)
expect_equal(as.numeric(crossprod("z" * X, "w")) / 1e-200, 2)
D <- design_matrix(~ 0 + x + z, con, table = "wide")
G <- crossprod(D, "w" * D)
expect_identical(G, t(G))
expect_equal(G[1, 2] / 1e-200, 2)
D <- design_matrix(~ 0 + z + x, con, table = "large")
G <- crossprod(D, "w" * D)
expect_identical(G, t(G))
expect_equal(G[1, 2] / 1e306, 1.935)

## Single rows where a * b, a * w or both leave the range. Powers of two give
## exact answers.
e <- rbind(
    c(-1074, 51, 51), c(51, -1074, 1023), c(-1074, 51, 1023), c(1, 1023, -1074), c(1023, 1, -1074),
    c(700, 700, -1000), c(-700, -700, 1000), c(-512, -512, -50), c(-900, -900, 726), c(3, 5, 1000)
)
for (i in seq_len(nrow(e))) {
    d <- data.frame(a = 2^e[i, 1L], b = 2^e[i, 2L], w = -2^e[i, 3L], y = 2^e[i, 2L])
    DBI::dbWriteTable(con, "one", d, overwrite = TRUE)
    D <- design_matrix(~ 0 + a + b, con, table = "one")
    want <- -2^(outer(e[i, 1:2], e[i, 1:2], "+") + e[i, 3L])
    expect_identical(unname(crossprod(D, D * "w")), want)
    expect_identical(unname(gram_diagonal(D, weights = "w")), diag(want))
}

## A subnormal value, whose products with the others have 28 bits: only b * w
## keeps the result right.
b <- 2^27 + 0.5
DBI::dbWriteTable(con, "one", data.frame(a = 2^-1074, b = b), overwrite = TRUE)
A <- design_matrix(~ 0 + a + b, con, table = "one")
G <- crossprod(A, A * "b")
expect_equal(G[1L, 2L] / (b^2 * 2^-1074), 1, tolerance = 1e-15)

## Zeros and infinite values among extreme ones: a, b, w and a * b * w.
e <- rbind(
    c(Inf, 1e-200, 1e-200, Inf), c(1e-200, Inf, 1e-200, Inf), c(1e-200, 1e-200, Inf, Inf),
    c(0, 1e200, 1e200, 0), c(1e200, 0, 1e200, 0), c(1e200, 1e200, 0, 0), c(Inf, 0, 1e200, NaN)
)
for (i in seq_len(nrow(e))) {
    DBI::dbWriteTable(con, "one", data.frame(a = e[i, 1L], b = e[i, 2L], w = e[i, 3L]), overwrite = TRUE)
    for (fo in list(~ 0 + a + b, ~ 0 + b + a)) {
        A <- design_matrix(fo, con, table = "one")
        expect_equal(crossprod(A, A * "w")[1L, 2L], e[i, 4L])
    }
}

## One such row among ordinary ones, within groups and with every operand:
## the same as in memory. The scan is sent again for this table only.
set.seed(2)
d <- data.frame(
    f = rep(c("a", "b", "c"), 20), g = rep(c("u", "v"), each = 30), i = rep(1:4, 15),
    x = rnorm(60), z = rnorm(60), w = runif(60), s = runif(60), y = rnorm(60)
)
bad <- d
bad$x[7] <- 1e200
bad$z[7] <- 3e-200
bad$w[7] <- 1e-190
bad$s[8] <- 1e-300
bad$y[7] <- 1e180
log <- new.env()
for (nm in c("d", "bad")) {
    m <- get(nm)
    DBI::dbWriteTable(con, "rows", m, overwrite = TRUE)
    for (fo in list(~ x + z + i, ~ f * x + g + z, ~ x * z + f, ~ x:z + f:x)) {
        D <- design_matrix(fo, con, table = "rows")
        M <- model.matrix(fo, m)
        same <- function(a, b) expect_true(all(near_each(a, b, 1e-12)))
        expect_equal(ncol(D), ncol(M)) # (reads the levels)
        log$sql <- NULL
        old <- options(xtx.sql_log = log)
        G <- crossprod(D, D * "w")
        options(old)
        expect_equal(length(log$sql), if (nm == "d") 1L else 2L)
        same(G, crossprod(M, m$w * M))
        same(crossprod(D), crossprod(M))
        same(crossprod("s" * D), crossprod(m$s * M))
        same(crossprod("s" * D, ("s" * D) * "w"), crossprod(m$s * M, m$w * m$s * M))
        ## (not `m$w * M^2`: the square of 1e200 is infinite, and w * x * x is not)
        same(gram_diagonal(D, weights = "w"), colSums(m$w * M * M))
        same(crossprod(D, "y"), crossprod(M, m$y))
        r <- design_fuse(w = crossprod(D, D * "w"), s = crossprod("s" * D), t = colSums(D))
        same(r$w, crossprod(M, m$w * M))
        same(r$s, crossprod(m$s * M))
        same(r$t, colSums(M))
    }
}

## On scoring with na.pass, only the columns using the missing part
## of a matrix variable are missing, including within groups.
fn <- function(x) cbind(x, suppressWarnings(log(x)))
d <- data.frame(x = 1:4, g = c(1, 1, 2, 2), f = c("a", "b", "a", "b"))
score <- d
score$x[2L] <- -1L
DBI::dbWriteTable(con, "score", score)
for (fo in list(~ fn(x), ~ fn(x) * f, ~ f:fn(x))) {
    M <- design_matrix(fo, d)
    D <- suppressMessages(design_matrix(M, con, table = "score"))
    X <- as.matrix(design_matrix(M, score))
    expect_equal(crossprod(D), crossprod(X))
    expect_equal(colSums(D), colSums(X))
    expect_equal(gram_diagonal(D), diag(crossprod(X)))
    expect_equal(unname(crossprod(D, "g")), unname(crossprod(X, score$g)))
    expect_equal(design_statistic(D, "sum", by = "g"), rowsum(X, score$g))
}
test_con_done(con)
