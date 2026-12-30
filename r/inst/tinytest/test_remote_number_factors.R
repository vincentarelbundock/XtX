## Factors of numbers in DuckDB: grouped as numbers, whatever the type, with
## the levels, products and predictions of model.matrix().
if (!at_home() || !requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("requires DuckDB at home")
}
library(XtX)
source("helpers.R")
con <- test_con()
same <- function(a, b, tol = 1e-12) expect_equal(unname(as.matrix(a)), unname(as.matrix(b)), tolerance = tol)

set.seed(7)
n <- 300
d <- data.frame(
    k = sample(c(-2, 0, 5, 100000, 2015), n, TRUE), g = sample(c("u", "v"), n, TRUE),
    x = rnorm(n), w = runif(n), y = rnorm(n)
)
d$k[c(4, 40)] <- NA
DBI::dbWriteTable(con, "raw", d)
queries <- function(expr) {
    log <- new.env()
    old <- options(xtx.sql_log = log)
    on.exit(options(old))
    force(expr)
    log$sql
}
for (type in c("INTEGER", "BIGINT", "HUGEINT", "DOUBLE", "FLOAT", "DECIMAL(12, 2)")) {
    DBI::dbExecute(con, sprintf("CREATE OR REPLACE TABLE t AS SELECT * REPLACE (CAST(k AS %s) AS k) FROM raw", type))
    m <- DBI::dbGetQuery(con, "SELECT * FROM t WHERE k IS NOT NULL")
    for (fo in list(~ factor(k) + x, ~ as.factor(k) * x + g, ~ as.character(k) + g, ~ 0 + factor(k):g)) {
        expect_silent(D <- design_matrix(fo, con, table = "t"))
        M <- model.matrix(fo, m)
        expect_identical(colnames(D), colnames(M))
        same(crossprod(D), crossprod(M))
        same(crossprod(D, weights = "w"), crossprod(M, m$w * M))
        same(crossprod(D, "y"), crossprod(M, m$y))
        same(colSums(D), colSums(M))
        same(design_statistic(D, "sum", by = "g"), rowsum(M, m$g))
        b <- rnorm(ncol(M))
        expect_equal(sum((D %*% b)^2), sum((M %*% b)^2))
        r <- design_fuse(a = crossprod(D), w = crossprod(D, weights = "w"), s = colSums(D),
                         k = design_statistic(D, "sum", by = "k"))
        same(r$a, crossprod(M))
        same(r$w, crossprod(M, m$w * M))
        same(r$s, colSums(M))
        same(r$k, rowsum(M, m$k))
    }
    D <- design_matrix(~ factor(k) + g, con, table = "t")
    M <- model.matrix(~ factor(k) + g, m)
    same(design_fuse({ crossprod(D) }, compress = TRUE), crossprod(M))
    ## one statement for two products
    log <- queries(design_fuse(a = crossprod(D), b = crossprod(D, "y")))
    expect_equal(length(log), 1L)
    ## a specification from memory, and new levels
    S <- design_matrix(~ factor(k) * x, m)
    same(crossprod(design_matrix(S, con, table = "t", na.action = na.omit)), crossprod(model.matrix(~ factor(k) * x, m)))
    DBI::dbExecute(con, "CREATE OR REPLACE TABLE new AS SELECT * REPLACE (k + 1 AS k) FROM t")
    expect_error(crossprod(design_matrix(S, con, table = "new")), "new level")
}

## NaN is missing, and -0 is 0
DBI::dbExecute(con, "CREATE TABLE z AS SELECT * FROM (VALUES (0.0::DOUBLE, 1.0), ('-0.0'::DOUBLE, 2.0), ('NaN'::DOUBLE, 4.0), (1.0, 8.0)) AS t(k, x)")
D <- design_matrix(~ 0 + factor(k), con, table = "z")
expect_identical(colnames(D), c("factor(k)0", "factor(k)1"))
expect_equal(unname(as.numeric(crossprod(D, "x"))), c(3, 8))
expect_equal(nrow(D), 3)
expect_equal(sum(D %*% c(1, 10)), 12)

## Values that are not whole are evaluated in R, as before
DBI::dbExecute(con, "CREATE TABLE half AS SELECT k / 2 AS k FROM raw")
expect_message(D <- design_matrix(~ factor(k), con, table = "half"), "not whole numbers")
same(crossprod(D), crossprod(model.matrix(~ factor(k / 2), m)))

## Neighbours above 2^53 are different levels
DBI::dbExecute(con, "CREATE TABLE big AS SELECT 9007199254740992 + i % 3 AS k, i AS x FROM range(9) AS t(i)")
D <- design_matrix(~ 0 + factor(k), con, table = "big")
expect_identical(colnames(D), paste0("factor(k)900719925474099", 2:4))
expect_equal(unname(crossprod(D)), diag(3, 3))
expect_equal(unname(as.numeric(crossprod(D, "x"))), c(9, 12, 15))
expect_equal(sum(D %*% c(1, 10, 100)), 333)
expect_equal(unname(design_fuse({ crossprod(D) }, compress = TRUE)), diag(3, 3))
## R would read two of them as one number
expect_error(as.matrix(D), "2^53", fixed = TRUE)
D <- design_matrix(~ x, con, table = "big")
expect_error(design_statistic(D, "sum", by = "k"), "2^53", fixed = TRUE)
r <- design_statistic(D, "sum", by = DBI::SQL("CAST(s.k AS VARCHAR)"))
expect_equal(unname(r[, "x"]), c(9, 12, 15))
test_con_done(con)
