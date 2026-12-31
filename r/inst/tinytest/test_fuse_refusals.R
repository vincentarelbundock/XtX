if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

set.seed(4)
n <- 400L
d <- data.frame(
    y = rnorm(n), f = sample(letters[1:3], n, TRUE), i = sample(1:3, n, TRUE),
    g = sample(c("u", "v"), n, TRUE), w = runif(n)
)
d$yn <- replace(d$y, 1:20, NA)
d$yi <- replace(d$y, 5L, Inf)
d$gn <- replace(d$g, 1:20, NA)
con <- test_con()
DBI::dbWriteTable(con, "d", d)
R <- design_matrix(y ~ f + i, con, table = "d")
other <- design_matrix(y ~ i, con, table = "d")
D <- design_matrix(y ~ f + i, d)
X <- as.matrix(D)
y <- with(R, y)
b <- c(1, -1, 0.5, 2)

a <- design_cells(R, y = y)
expect_equal(crossprod(a$X, a$totals$y - a$n * drop(a$X %*% b)),
             crossprod(X, d$y - X %*% b), check.attributes = FALSE)
expect_equal(sum(a$totals$y) / sum(a$n), mean(d$y))
expect_error(design_cells(R, yn = with(R, yn)), "missing row operands")
expect_error(design_cells(R, yi = with(R, yi)), "non-finite cell moments")
expect_error(design_cells(R, y = with(other, y)), "multiple designs")
expect_error(design_cells("w" * R), "pre-scaled")
expect_error(design_cells(R, by = "gn"), "missing cluster keys")
expect_error(design_cells(D), "DuckDB")
expect_error(design_cells(R, y), "uniquely named")
expect_error(design_cells(R, y = y, y = y), "uniquely named")
expect_error(design_cells(R, y = d$y), "remote column")
expect_error(design_cells(R, y = cbind(y, y)), "matrix column")
expect_error(design_cells(R, g = with(R, g)), "nonnumeric")
expect_error(design_cells(R, by = c("f", "i")), "column name")
expect_error(design_cells(R, by = "no_such_key"), "no column")
expect_error(design_cells(R, by = DBI::SQL("g")), "column name")
pass <- design_matrix(~ i, con, table = "d", na.action = na.pass)
expect_error(design_cells(pass), "retaining missing")
old <- options(xtx.remote_compress_max = 4)
expect_error(design_cells(R), "more cells than xtx.remote_compress_max")
options(old)
expect_equal(sum(design_cells(R)$n), n)
test_con_done(con)
