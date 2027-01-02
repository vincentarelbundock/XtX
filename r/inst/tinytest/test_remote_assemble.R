## The assembly of remote products in the core (core/assemble.c): the dense
## table with the kernels' contraction and the cell-by-cell addition (chosen
## by the cap of the table, option xtx.remote_assemble_cap) and the general
## terms (without the contrasts of the factors one by one)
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
    by_k <- list(sql = "s.k", name = "k")
    cs <- XtX:::xtx_sql_colsums(D, by_k, "s.w", FALSE)
    expect_true(paths()[["dense"]] == 0 && paths()[["direct"]] > 0, info = "direct")
    options(op)
    cs0 <- XtX:::xtx_sql_colsums(D, by_k, "s.w", FALSE)
    expect_equal(cs, cs0, tolerance = 1e-12, info = deparse(fm))
    expect_equal(unname(cs0), unname(rowsum(d$w * X, d$k)), tolerance = 1e-10, info = deparse(fm))
    ## general terms: the fallback grid holds the contrasts as a whole
    D2 <- XtX:::xtx_sql_prepare(D, NULL)
    expect_identical(D2$sql_layout, "grid", info = deparse(fm))
    D2$cache <- list2env(as.list(D$cache), parent = emptyenv())
    D2$cache$units <- NULL
    g <- XtX:::xtx_sql_moments(D2, "s.y", "s.w")
    expect_equal(g$xtx, ref$xtx, tolerance = 1e-12, info = deparse(fm))
    expect_equal(g$xty, ref$xty, tolerance = 1e-12, info = deparse(fm))
    expect_true(paths()[["dense"]] == 0, info = "general terms: direct")
    expect_equal(XtX:::xtx_sql_colsums(D2, by_k, "s.w", FALSE), cs0, tolerance = 1e-12, info = deparse(fm))
    ## a factor without any contrasts is an error, not a crash
    D2$sql_terms <- lapply(D2$sql_terms, function(t) { t$C <- NULL; t })
    D2$cache$units <- NULL
    expect_error(XtX:::xtx_sql_moments(D2, "s.y", "s.w"), "has no contrasts", info = deparse(fm))
    expect_error(XtX:::xtx_sql_colsums(D2, by_k, "s.w", FALSE), "has no contrasts", info = deparse(fm))
}

## SQL multiplies scalar numeric columns, so their terms reach the core with
## no component, as the intercept does. Each keeps its own sum.
for (fm in list(~ x, ~ x + z, ~ 0 + x + z, ~ x + z + x:z, ~ x + z + f, ~ x * f + z)) {
    D <- suppressMessages(design_matrix(fm, con, table = "a"))
    X <- model.matrix(fm, d)
    for (cap in list(NULL, 1)) {
        op <- options(xtx.remote_assemble_cap = cap)
        info <- paste(deparse(fm), "cap", cap)
        expect_equal(unname(colSums(D)), unname(colSums(X)), info = info)
        expect_equal(unname(gram_diagonal(D, "w")), unname(colSums(d$w * X^2)), info = info)
        expect_equal(unname(design_statistic(D, "sum", by = "k", weights = "w")),
                     unname(rowsum(d$w * X, d$k)), info = info)
        options(op)
    }
}

## Column sums of remote designs through the core (Kata y0cf; was
## test_remote_y0cf.R): the group totals, the terms with missing values and
## the statements come from the generator (core/sql.c).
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

cs <- XtX:::xtx_sql_colsums(D, NULL, "s.w", FALSE)
expect_equal(unname(cs), unname(colSums(d$w * M)), tolerance = 1e-12)
expect_equal(unname(XtX:::xtx_sql_colsums(D, NULL, NULL, TRUE)), unname(colMeans(M)), tolerance = 1e-12)
gs <- XtX:::xtx_sql_colsums(D, by_k, "s.w", FALSE)
expect_equal(unname(gs), unname(rowsum(d$w * M, d$k)), tolerance = 1e-12)
expect_identical(rownames(gs), as.character(1:4))
## group totals: the sum of an expression within each group, NA where any is missing
tot <- XtX:::xtx_sql_colsums(D, by_k, "s.w", FALSE, group_totals = c("s.w", "s.y"))
expect_equal(tot$keys, 1:4)
expect_equal(unname(tot$sums), unname(rowsum(d$w * M, d$k)), tolerance = 1e-12)
expect_equal(unname(tot$totals[, 1L]), as.vector(tapply(d$w, d$k, sum)), tolerance = 1e-12)
expect_equal(unname(tot$totals[, 2L]), as.vector(tapply(d$y, d$k, sum)), tolerance = 1e-12)

## the plan: statements and where each sum is (the order of the items is part of the statement)
p <- XtX:::xtx_sql_colsums_plan(D, "s.k", "s.w", c("s.w", "s.y"), integer(), rep(TRUE, length(D$sql_terms)))
expect_equal(length(p$sql), 1L)
expect_true(grepl("CAST((s.w) AS DOUBLE) AS __xtx_total1", p$base, fixed = TRUE))
r <- p$roles[, 1L]
R <- XtX:::xtx_sql_roles
expect_identical(r[seq_len(6L)], unname(R[c("TOTAL", "TOTAL", "TOTALNULL", "TOTALNULL", "N", "NAW")]))
expect_identical(unname(p$roles[1:2, 2L]), 1:2)
## a term with missing values: its indicator is a sum of its own
pb <- XtX:::xtx_sql_colsums_plan(D, "s.k", NULL, character(), 2L, rep(TRUE, length(D$sql_terms)))
expect_true(grepl("CASE WHEN COALESCE(", pb$base, fixed = TRUE) && grepl("__xtx_bad2", pb$base, fixed = TRUE))
expect_identical(unname(pb$roles[2L, 1:2]), c(R[["BAD"]], 2L))
## without a group no indicator, and a part left out stays out
pu <- XtX:::xtx_sql_colsums_plan(D, NULL, NULL, character(), 2L, c(FALSE, rep(TRUE, length(D$sql_terms) - 1L)))
expect_false(grepl("__xtx_bad", pu$base, fixed = TRUE))
expect_equal(sum(pu$roles[, 1L] == R[["TERM"]]), length(D$sql_terms) - 1L)

test_con_done(con)
