## pnorm(), qnorm(), dnorm() and pcauchy() of remote columns in with()
## (Kata hy54): each row as stats:: computes it, NA and NaN apart, for the upper
## tail of tiny probabilities (qnorm by symmetry, not 1 - p), p at 0 and 1
## and outside [0, 1], infinite and missing values, and locations and scales
## that are zero, negative, infinite, missing or columns.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
source("helpers.R")
library(XtX)

con <- test_con()
p <- c(1e-20, 1e-30, 1e-40, 0, 1, 0.3, 0.7, 1 - 1e-12, -0.1, 1.1, NA, NaN, Inf, -Inf, 0.5, 0.02, 0.98)
x <- c(-60, -3, 0, 2, 7, 60, Inf, -Inf, NA, NaN, 1, -1, 0.5, 3, 0, 38.6, -45)
d <- data.frame(id = seq_along(p), p = p, x = x)
DBI::dbWriteTable(con, "d", d)
R <- design_matrix(~ id, con, table = "d")
id <- XtX:::design_column(R, "id")
rows <- function(col) {
    m <- XtX:::xtx_p_collect(XtX:::xtx_c_cbind(id, col))
    m[order(m[, 1L]), 2L]
}
same <- function(a, b) {
    identical(is.na(a), is.na(b)) && identical(is.nan(a), is.nan(b)) &&
        isTRUE(all.equal(a[!is.na(a)], b[!is.na(b)], tolerance = 1e-14))
}
check <- function(e) {
    e <- substitute(e)
    expect_true(same(rows(eval(call("with", R, e))), suppressWarnings(eval(e, d))), info = deparse(e))
}

check(qnorm(p, lower.tail = FALSE))
expect_equal(rows(with(R, qnorm(p, lower.tail = FALSE)))[1:3], qnorm(p[1:3], lower.tail = FALSE), tolerance = 1e-15)
check(qnorm(p))
check(qnorm(p, 1, 2))
check(qnorm(p, 1, 2, lower.tail = FALSE))
check(pnorm(x))
check(pnorm(x, lower.tail = FALSE))
check(dnorm(x))
check(dnorm(x, 1, 2))
check(pcauchy(x))
check(pcauchy(x, 1, 2, lower.tail = FALSE))
for (s in c(-1, 0, Inf, NaN, NA)) {
    for (m in c(1, Inf)) {
        check(qnorm(p, m, s))
        check(qnorm(p, m, s, lower.tail = FALSE))
        check(pnorm(x, m, s))
        check(pnorm(x, m, s, lower.tail = FALSE))
        check(dnorm(x, m, s))
        check(pcauchy(x, m, s))
        check(pcauchy(x, m, s, lower.tail = FALSE))
    }
}
check(qnorm(p, NA_real_))
## locations and scales that are columns
check(qnorm(p, x, x))
check(qnorm(p, x, x, lower.tail = FALSE))
check(qnorm(0.3, x, x))
check(qnorm(p, x, 0))
check(pnorm(p, x, x))
check(pnorm(p, x, x, lower.tail = FALSE))
check(pnorm(x, x, 0))
check(dnorm(p, x, x))
check(dnorm(x, x, 0))
check(pcauchy(p, x, x))
check(pcauchy(p, x, x, lower.tail = FALSE))

## nested calls (Kata mz14): DuckDB expands the macros inline, a copy of the
## argument at each reference in the body, so a nested call that is not
## bound once grows multiplicatively (qnorm(pnorm(x)): 12000 copies of x,
## seconds of planning). The plan before the optimizer (which finds the
## copies again, slowly) of f(g(x)) is about as long as those of f(x) and
## g(x) together, not their product.
DBI::dbExecute(con, "PRAGMA explain_output = 'all'")
plan <- function(col) {
    e <- DBI::dbGetQuery(con, sprintf("EXPLAIN (FORMAT json) SELECT %s FROM d AS s", unclass(col)$sql))
    sum(nchar(e[e[[1L]] == "logical_plan", 2L]))
}
size <- function(e) plan(eval(call("with", R, e)))
for (e in list(c(quote(qnorm(pnorm(x))), quote(qnorm(x)), quote(pnorm(x))),
               c(quote(pnorm(qnorm(p))), quote(pnorm(p)), quote(qnorm(p))),
               c(quote(pnorm(pnorm(pnorm(x)))), quote(pnorm(x)), quote(pnorm(x)), quote(pnorm(x))),
               c(quote(qnorm(pnorm(x, 1, 2), x, 2)), quote(qnorm(x, x, 2)), quote(pnorm(x, 1, 2))),
               c(quote(dnorm(pcauchy(x))), quote(dnorm(x)), quote(pcauchy(x))),
               c(quote(expm1(dnorm(x))), quote(expm1(x)), quote(dnorm(x))),
               c(quote(signif(pnorm(x), 3)), quote(signif(x, 3)), quote(pnorm(x))),
               c(quote(round(signif(x, 3), 1)), quote(round(x, 1)), quote(signif(x, 3))),
               c(quote(signif(signif(x, 3), 2)), quote(signif(x, 2)), quote(signif(x, 3)))))
    expect_true(size(e[[1L]]) < 2 * sum(vapply(e[-1L], size, 0)), info = deparse(e[[1L]]))
## (signif() alone: xtx_pow10() at a dozen places, without a list literal
## of 401 values at each)
expect_true(size(quote(signif(x, 3))) < 5 * size(quote(pnorm(x))))
DBI::dbExecute(con, "PRAGMA explain_output = 'physical_only'")
## (the values: each step as stats:: and base computes it from the remote
## values of the one inside)
inner <- function(e, f) {
    e <- substitute(e)
    expect_true(same(rows(eval(call("with", R, call(f, e)))), get(f)(rows(eval(call("with", R, e))))),
                info = paste(f, deparse(e)))
}
inner(pnorm(x), "qnorm")
inner(qnorm(p), "pnorm")
inner(pnorm(pnorm(x)), "pnorm")
inner(pcauchy(x), "dnorm")
inner(dnorm(x), "expm1")
inner(pnorm(x, 1, 2), "qnorm")
expect_true(same(rows(with(R, qnorm(pnorm(x, 1, 2), x, 2))), qnorm(rows(with(R, pnorm(x, 1, 2))), x, 2)))
expect_true(same(rows(with(R, dnorm(pnorm(x), 0.5, x))), suppressWarnings(dnorm(rows(with(R, pnorm(x))), 0.5, x))))
expect_identical(rows(with(R, signif(pnorm(x), 3))), signif(rows(with(R, pnorm(x))), 3))
expect_identical(rows(with(R, round(qnorm(p), 2))), round(rows(with(R, qnorm(p))), 2))
expect_identical(rows(with(R, round(signif(x, 3), 1))), round(signif(x, 3), 1))
expect_identical(rows(with(R, signif(signif(x, 3), 2))), signif(signif(x, 3), 2))
## qnorm() undoes pnorm() where pnorm(x) is not 0 or 1 to the last bit
ok <- is.finite(x) & abs(x) < 5
expect_equal(rows(with(R, qnorm(pnorm(x))))[ok], x[ok], tolerance = 1e-12)

test_con_done(con)
