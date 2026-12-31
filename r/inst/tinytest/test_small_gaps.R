gram_diagonal <- XtX:::gram_diagonal
if (!at_home()) { exit_file("at home only: not run on CRAN") }

## Products take logical values as 0 and 1, as base R does.
d <- data.frame(y = c(2, 1, 4, 3, 6, 5), x = c(1, 0, 2, 1, 3, 5), s = c("b", "A", "a"), on = c(TRUE, FALSE, TRUE, TRUE, FALSE, TRUE))
D <- design_matrix(~ x + s, d)
X <- model.matrix(~ x + s, d)
attributes(X)[c("assign", "contrasts")] <- NULL
rows <- function(x) { rownames(x) <- NULL; x }
L <- d$on
b <- c(TRUE, FALSE, TRUE, TRUE)
expect_equal(crossprod(D, L), crossprod(X, L))
expect_equal(t(D) %*% L, t(X) %*% L)
expect_equal(crossprod(L, D), crossprod(L, X))
expect_equal(L %*% D, L %*% X)
expect_equal(crossprod(D, cbind(u = L, v = !L)), crossprod(X, cbind(u = L, v = !L)))
expect_equal(crossprod(D[, 1:2], L), crossprod(X[, 1:2], L))
expect_equal(D %*% b, unname(X %*% b))
expect_equal(D[, 1:2] %*% b[1:2], unname(X[, 1:2] %*% b[1:2]))
expect_equal(crossprod(D, weights = L), crossprod(X, L * X))
expect_equal(crossprod(L * D), crossprod(L * X))
expect_equal(gram_diagonal(D, L), colSums(L * X^2))
expect_equal(design_fuse(xy = crossprod(D, L))$xy, crossprod(X, L))
expect_error(crossprod(D, factor(d$s)), "'y'")

## A product keeps the column names of its right side.
B <- matrix(as.numeric(1:8), 4, dimnames = list(NULL, c("one", "two")))
M <- cbind(p = 1:3, q = 3:1)
g <- design_groups(D, d["s"])
expect_equal(D %*% B, rows(X %*% B))
expect_equal(D[, 1:2] %*% B[1:2, ], rows(X[, 1:2] %*% B[1:2, ]))
expect_equal((D + D) %*% B, rows(2 * X %*% B))
expect_equal(tcrossprod(D, t(B)), rows(X %*% B))
expect_equal(design_fuse(m = D %*% B)$m, rows(X %*% B))
expect_equal(colnames(g %*% M), c("p", "q"))
expect_null(dimnames(D %*% unname(B)))

if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
R <- design_matrix(~ x + s, con, table = "d")
expect_equal(colnames(R %*% B), c("one", "two"))
expect_equal(colnames(R[, 1:2] %*% B[1:2, ]), c("one", "two"))
expect_equal(colnames(design_groups(R, "s") %*% M), c("p", "q"))
expect_equal(colnames(qr.coef(qr(R), with(R, cbind(a = y, b = y^2)))), c("a", "b"))

## A column name in `by` groups a remote column, for each statistic.
y <- with(R, y)
key <- design_groups(R, "s")
for (stat in c("sum", "mean", "max", "var", "nobs")) {
    expect_equal(design_statistic(y, stat, by = "s"), design_statistic(y, stat, by = key), info = stat)
}
expect_equal(design_statistic(y, "sum", by = "s", weights = "x"), design_statistic(y, "sum", by = key, weights = "x"))
expect_equal(c(design_statistic(y, "sum", by = DBI::SQL("x > 1"))), c(6, 15))

## A closed connection, or a design of another session, has a clear error.
file <- tempfile(fileext = ".rds")
saveRDS(R, file)
expect_error(crossprod(readRDS(file)), "make the design again")
DBI::dbDisconnect(con, shutdown = TRUE)
expect_error(crossprod(R), "is closed.*make the design again")
expect_error(design_matrix(~ x, con, table = "d"), "is closed")

## With bigint = "integer64", a BIGINT column is a number, as without it.
if (requireNamespace("bit64", quietly = TRUE)) {
    results <- lapply(c("numeric", "integer64"), function(big) {
        con <- DBI::dbConnect(duckdb::duckdb(), bigint = big)
        on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
        DBI::dbExecute(con, paste(
            "CREATE TABLE d AS SELECT (range - 5)::BIGINT AS i, range % 3 AS w, (range % 4)::DOUBLE AS x,",
            "9007199254740993 + range % 4 AS id FROM range(40)"
        ))
        R <- design_matrix(~x, con, table = "d")
        list(
            crossprod(design_matrix(~ i + I(i^2), con, table = "d")),
            crossprod(design_matrix(~ factor(i), con, table = "d")),
            crossprod(R, weights = "w"), crossprod("w" * R), crossprod(R, "i"),
            as.vector(design_matrices(~x, con, table = "d", weights = w)$weights),
            ## (keys beyond 2^53 stay apart)
            design_statistic(R, "sum", by = "id")
        )
    })
    expect_equal(results[[2L]], results[[1L]])
    expect_equal(nrow(results[[2L]][[7L]]), 4L)
}
