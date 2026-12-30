## Remote products with missing values
## (the fits on remote data are tested in xtx.fit).
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

con <- test_con()
same <- function(a, b, tol = 1e-7) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

set.seed(42)
n <- 3000
d <- data.frame(
    xd = sample(1:5, n, TRUE),
    xc = rnorm(n),
    f1 = sample(c("b", "a", "c", "d"), n, TRUE),
    f2 = factor(sample(c("u", "v", "w"), n, TRUE), levels = c("w", "u", "v", "unused")),
    lg = sample(c(TRUE, FALSE), n, TRUE),
    w = runif(n, 0.5, 2),
    cl = sample(1:30, n, TRUE),
    id = seq_len(n)
)
d$y <- d$xd + d$xc + as.integer(factor(d$f1)) + rnorm(n)
d$xs <- 100 * d$xc + 1e7 # far from zero, not aliased by lm()
d$xt <- d$xc + 1e7 # so close to aliased that lm() drops it
d$xd7 <- d$xd + 1e7
d$f3 <- d$f1 # aliased with f1
d$y[c(3, 50)] <- NA
d$f1[7] <- NA
d$xc[9] <- NaN
d$w[11] <- 0
DBI::dbWriteTable(con, "d", d)
dd <- DBI::dbReadTable(con, "d")

## a response or weights column with missing values: NA
D <- design_matrix(y ~ xd + f1, con, table = "d")
expect_true(all(is.na(crossprod(D, "xc"))))
## na.pass (NA where the dense computation has it)
spec <- design_matrix(~ xd + f1, dd[1:100, ])
Dp <- design_matrix(spec, con, table = "d")
M <- design_matrix(spec, dd)
expect_true(same(crossprod(Dp), crossprod(M)))
expect_identical(is.na(crossprod(Dp)), is.na(crossprod(M)))

## X'Y needs no quadratic set of Y'Y sums.
D <- design_matrix(~ 0 + xd, con, table = "d")
log <- new.env()
op <- options(xtx.sql_log = log)
xy <- crossprod(D, c("w", "id"))
options(op)
expect_equal(unname(xy), unname(crossprod(d$xd, as.matrix(d[c("w", "id")]))))
sql <- grep("^WITH b AS", log$sql, value = TRUE)
expect_equal(length(sql), 1L)
expect_false(grepl("__xtx_y[0-9]+ \\* __xtx_y", sql))
yy <- XtX:::xtx_sql_moments(D, c("s.w", "s.id"), gram = FALSE, transpose = FALSE)
expect_null(yy$xty)
expect_equal(yy$yty, unname(crossprod(as.matrix(d[c("w", "id")]))))

test_con_done(con)
