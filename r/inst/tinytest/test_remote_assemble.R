## The assembly of remote products in the core (core/assemble.c): the dense
## table with the kernels' contraction and the cell-by-cell addition (chosen
## by the cap of the table, option xtx.remote_assemble_cap) and the general
## terms (a design rebuilt from its description has no contrasts one by one)
## give the same products as the in-memory design.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(XtX)
source("helpers.R")
con <- test_con()
set.seed(5)
n <- 400
d <- data.frame(y = rnorm(n), x = rnorm(n), z = runif(n), w = runif(n) + .5, k = sample(1:3, n, TRUE),
                f = sample(letters[1:5], n, TRUE), g = sample(LETTERS[1:7], n, TRUE), stringsAsFactors = FALSE)
DBI::dbWriteTable(con, "a", d)
paths <- function() XtX:::the$assembled
for (fm in list(y ~ f * g + x, y ~ f * x + poly(z, 2):g, y ~ 0 + f:g + x:z)) {
    D <- suppressMessages(design_matrix(fm, con, table = "a", contrasts.arg = list(f = "contr.sum")))
    X <- model.matrix(fm, d, contrasts.arg = list(f = "contr.sum"))
    ref <- XtX:::xtx_sql_moments(D, "s.y", "s.w")
    expect_equal(unname(ref$xtx), unname(crossprod(X, d$w * X)), info = deparse(fm))
    expect_equal(unname(ref$xty), unname(crossprod(X, d$w * d$y)), info = deparse(fm))
    expect_true(paths()[["dense"]] > 0, info = "xty: dense tables")
    ## the direct way, for every pair
    op <- options(xtx.remote_assemble_cap = 1)
    m <- XtX:::xtx_sql_moments(D, "s.y", "s.w")
    expect_equal(m$xtx, ref$xtx, tolerance = 1e-12, info = deparse(fm))
    expect_equal(m$xty, ref$xty, tolerance = 1e-12, info = deparse(fm))
    cs <- XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE)
    expect_true(paths()[["dense"]] == 0 && paths()[["direct"]] > 0, info = "direct")
    options(op)
    cs0 <- XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE)
    expect_equal(cs, cs0, tolerance = 1e-12, info = deparse(fm))
    expect_equal(unname(cs0), unname(rowsum(d$w * X, d$k)), tolerance = 1e-10, info = deparse(fm))
    ## general terms: a design rebuilt from its description
    D2 <- XtX:::xtx_remote_from_spec(XtX:::xtx_remote_describe(D), con)
    g <- XtX:::xtx_sql_moments(D2, "s.y", "s.w")
    expect_equal(g$xtx, ref$xtx, tolerance = 1e-12, info = deparse(fm))
    expect_equal(g$xty, ref$xty, tolerance = 1e-12, info = deparse(fm))
    expect_true(paths()[["dense"]] == 0, info = "general terms: direct")
    expect_equal(XtX:::xtx_sql_colsums(D2, NULL, NULL, FALSE), colSums(X), ignore_attr = TRUE, tolerance = 1e-10)
}
test_con_done(con)
