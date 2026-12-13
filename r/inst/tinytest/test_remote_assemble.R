## The assembly of remote products in the core (core/assemble.c): the dense
## table with the kernels' contraction and the cell-by-cell addition (chosen
## by the cap of the table, option xtx.remote_assemble_cap) and the general
## terms (a design rebuilt from its description has no contrasts one by one)
## give the same products as the in-memory design.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")
con <- test_con()
set.seed(5)
n <- 400
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    w = runif(n) + 0.5,
    k = sample(1:3, n, TRUE),
    f = sample(letters[1:5], n, TRUE),
    g = sample(LETTERS[1:7], n, TRUE),
    stringsAsFactors = FALSE
)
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

## Column sums of remote designs through the core (Kata y0cf; was
## test_remote_y0cf.R): the group totals, the terms with missing values and
## the compressed path's statements come from the generator (core/sql.c),
## and the compressed assembly (the design of the cells, their weighted
## column sums by group) from core/assemble.c, exactly as R's colSums() and
## rowsum() add.
## the core's cell sums are those of colSums() (long double) and rowsum() (double, in cell order)
set.seed(11)
X <- matrix(rnorm(300 * 4) * 10^sample(-3:3, 1200, TRUE), 300, 4)
w <- runif(300) * 5
g <- sample(0:6, 300, TRUE)
expect_identical(.Call(XtX:::C_xtx_remote_cell_colsums, X, w, 0L, NULL), colSums(w * X))
expect_identical(.Call(XtX:::C_xtx_remote_cell_colsums, X, w, 7L, as.integer(g)), unname(rowsum(w * X, g)))
expect_identical(.Call(XtX:::C_xtx_remote_cell_colsums, X, NULL, 0L, NULL), colSums(X))

n <- 600
d <- data.frame(
    y = rnorm(n),
    x = sample(c(0.5, 1, 2), n, TRUE),
    w = sample(1:3, n, TRUE) + 0.5,
    k = sample(1:4, n, TRUE),
    f = sample(letters[1:3], n, TRUE),
    h = sample(LETTERS[1:2], n, TRUE),
    stringsAsFactors = FALSE
)
DBI::dbWriteTable(con, "cs", d)
fm <- y ~ f * h + x
D <- suppressMessages(design_matrix(fm, con, table = "cs"))
M <- model.matrix(fm, d)
cap <- 1e5

## compressed column sums: the design of the cells equals the in-memory design's distinct rows
cs <- XtX:::xtx_sql_colsums(D, NULL, "s.w", FALSE, cap = cap)
expect_equal(unname(cs), unname(colSums(d$w * M)), tolerance = 1e-12)
expect_equal(unname(XtX:::xtx_sql_colsums(D, NULL, NULL, TRUE, cap = cap)), unname(colMeans(M)), tolerance = 1e-12)
gs <- XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE, cap = cap)
expect_equal(unname(gs), unname(rowsum(d$w * M, d$k)), tolerance = 1e-12)
expect_identical(rownames(gs), as.character(1:4))
## the same as the scan that is not compressed
expect_equal(gs, XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE), tolerance = 1e-12)
expect_null(XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE, cap = 2))

## group totals: the sum of an expression within each group, NA where any is missing
tot <- XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE, group_totals = c("s.w", "s.y"))
expect_equal(tot$keys, 1:4)
expect_equal(unname(tot$sums), unname(rowsum(d$w * M, d$k)), tolerance = 1e-12)
expect_equal(unname(tot$totals[, 1L]), as.vector(tapply(d$w, d$k, sum)), tolerance = 1e-12)
expect_equal(unname(tot$totals[, 2L]), as.vector(tapply(d$y, d$k, sum)), tolerance = 1e-12)
totc <- XtX:::xtx_sql_colsums(D, "s.k", "s.w", FALSE, cap = cap, group_totals = "s.w")
expect_equal(unname(totc$totals[, 1L]), as.vector(tapply(d$w, d$k, sum)), tolerance = 1e-12)
expect_equal(totc$sums, tot$sums, tolerance = 1e-12)

## the plan: statements and where each sum is (the order of the items is part of the statement)
p <- XtX:::xtx_sql_colsums_plan(D, "s.k", "s.w", c("s.w", "s.y"), integer(), rep(TRUE, length(D$sql_terms)), NULL)
expect_equal(length(p$sql), 1L)
expect_true(grepl("CAST((s.w) AS DOUBLE) AS __xtx_total1", p$base, fixed = TRUE))
r <- p$roles[, 1L]
R <- XtX:::xtx_sql_roles
expect_identical(r[seq_len(6L)], unname(R[c("TOTAL", "TOTAL", "TOTALNULL", "TOTALNULL", "N", "NAW")]))
expect_identical(unname(p$roles[1:2, 2L]), 1:2)
## a term with missing values: its indicator is a sum of its own
pb <- XtX:::xtx_sql_colsums_plan(D, "s.k", NULL, character(), 2L, rep(TRUE, length(D$sql_terms)), NULL)
expect_true(grepl("CASE WHEN COALESCE(", pb$base, fixed = TRUE) && grepl("__xtx_bad2", pb$base, fixed = TRUE))
expect_identical(unname(pb$roles[2L, 1:2]), c(R[["BAD"]], 2L))
## without a group no indicator, and a part left out stays out
pu <- XtX:::xtx_sql_colsums_plan(D, NULL, NULL, character(), 2L, c(FALSE, rep(TRUE, length(D$sql_terms) - 1L)), NULL)
expect_false(grepl("__xtx_bad", pu$base, fixed = TRUE))
expect_equal(sum(pu$roles[, 1L] == R[["TERM"]]), length(D$sql_terms) - 1L)

## compressed patterns: cells, their rows, weights, response sums and the within-cell variation
for (wt in list(NULL, "CAST(s.w AS DOUBLE)")) {
    pt <- XtX:::xtx_sql_patterns(D, "CAST(s.y AS DOUBLE)", wt, mode = TRUE)
    key <- paste(d$f, d$h, d$x)
    ww <- if (is.null(wt)) rep(1, n) else d$w
    expect_equal(nrow(pt$x), length(unique(key)))
    expect_equal(sum(pt$n), n)
    expect_equal(sum(pt$sw), sum(ww), tolerance = 1e-12)
    expect_equal(sum(pt$sy), sum(ww * d$y), tolerance = 1e-12)
    within <- sum(tapply(seq_len(n), key, function(i) {
        m <- sum(ww[i] * d$y[i]) / sum(ww[i])
        sum(ww[i] * (d$y[i] - m)^2)
    }))
    expect_equal(sum(pt$within), within, tolerance = 1e-10)
}
## with keys (a column that adds to the cells)
ptk <- XtX:::xtx_sql_patterns(D, "CAST(s.y AS DOUBLE)", "CAST(s.w AS DOUBLE)", keys = "s.k", mode = TRUE)
expect_equal(ncol(ptk$keys), 1L)
expect_equal(nrow(ptk$x), length(unique(paste(d$f, d$h, d$x, d$k))))
expect_equal(sum(ptk$sw), sum(d$w), tolerance = 1e-12)

test_con_done(con)
