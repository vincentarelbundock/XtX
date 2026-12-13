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

test_con_done(con)
