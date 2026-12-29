if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("duckdb is not installed")
source("helpers.R")
library(XtX)
con <- test_con()
DBI::dbWriteTable(con, "d", data.frame(x = 1:5, y = c(2, 3, -5, 0, 1), w = 5:1))
D <- design_matrix(~x, con, table = "d")
y <- with(D, y)
w <- with(D, w)
log <- new.env()
op <- options(xtx.sql_log = log)
z <- design_fuse({
    list(A = crossprod(D), b = crossprod(D, y), ss = sum(y^2), s = sum(y), m = mean(y), n = nrow(D))
})
expect_equal(length(log$sql), 1L)
## Six entries of the augmented Gram matrix and two missing-value checks.
expect_true(length(gregexpr(" AS __xtx_a", log$sql, fixed = TRUE)[[1L]]) <= 8L)
expect_equal(c(z$ss, z$s, z$m, z$n), c(39, 1, 0.2, 5))
expect_equal(as.numeric(z$b), c(1, -2))
log$sql <- NULL
e <- y - D %*% c(1, 1)
z <- design_fuse({ list(A = crossprod(D, weights = e^2), ss = sum(e^2)) })
expect_equal(z$ss, as.numeric(z$A[1, 1]))
expect_true(!grepl("* cast(1 AS DOUBLE)", log$sql, fixed = TRUE))
options(op)
v <- with(D, ifelse(x == 1, NaN, y))
z <- design_fuse({ list(s = sum(v), ss = sum(v^2), t = sum(v, na.rm = TRUE), m = mean(v, na.rm = TRUE)) })
expect_true(is.nan(z$s) && is.nan(z$ss))
expect_equal(c(z$t, z$m), c(-1, -0.25))
## Overlapping regressors and instruments. Restore positions and labels
## after taking products of the five distinct columns.
d <- data.frame(x = 1:5, v = -2:2, z = 4:8, y = c(2, -1, 3, 0, 7), w = c(1, 0, -2, 3, 1))
DBI::dbWriteTable(con, "aug", d)
D <- design_matrix(~x + v + z, con, table = "aug")
X <- D[, c("(Intercept)", "x", "v"), drop = FALSE]
Z <- D[, c("(Intercept)", "x", "z"), drop = FALSE]
y <- with(D, y)
w <- with(D, w)
log$sql <- NULL
op <- options(xtx.sql_log = log)
S <- design_fuse({
    A <- cbind(X, Z, y)
    crossprod(A, w * A)
})
options(op)
expect_equal(length(log$sql), 1L)
expect_equal(length(gregexpr(" AS p[0-9]+", log$sql)[[1L]]), 25L)
B <- cbind(model.matrix(~x + v, d), model.matrix(~x + z, d), y = d$y)
expect_equal(S, crossprod(B, d$w * B))
expect_equal(crossprod(cbind(X, Z, y)), crossprod(B))
expect_equal(unname(crossprod(cbind(X, Z, y), y)), unname(crossprod(B, d$y)))

## Selectors of mixed designs share the same factor projection.
d$f <- c("a", "b", "b", "a", "b")
DBI::dbWriteTable(con, "mixed", d)
D <- design_matrix(~x + f + v, con, table = "mixed")
A <- cbind(D[, c(3, 2), drop = FALSE], D[, c(3, 4), drop = FALSE])
B <- model.matrix(~x + f + v, d)[, c(3, 2, 3, 4)]
expect_equal(crossprod(A, with(D, w) * A), crossprod(B, d$w * B))
expect_identical(unclass(A)$sql[1L], unclass(A)$sql[3L])

## Reversing the order of the products would mask overflow here.
DBI::dbWriteTable(con, "edges", data.frame(x = 1e-200, z = 1e200, w = 1e200, y = NA_real_))
D <- design_matrix(~x + z, con, table = "edges")
A <- cbind(D, D, with(D, y), with(D, y))
S <- crossprod(A, with(D, w) * A)
expect_true(is.infinite(S[2, 3]) && is.finite(S[3, 2]))
expect_true(all(is.na(S[7:8, ])) && all(is.na(S[, 7:8])))
test_con_done(con)
