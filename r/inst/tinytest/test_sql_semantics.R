## What the SQL must do, whatever its text: the results are those in memory, at the limits of the types, and on new data.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")
con <- test_con()
set.seed(3)
n <- 400
d <- data.frame(
    id = seq_len(n),
    x = rnorm(n),
    y = rnorm(n),
    w = runif(n) + 0.5,
    f = sample(c("a", "b", "c"), n, TRUE),
    e = factor(sample(c("p", "q", "r"), n, TRUE))
)
DBI::dbWriteTable(con, "d", d)
same <- function(a, b, info = NA) expect_equal(as.numeric(as.matrix(a)), as.numeric(as.matrix(b)), info = info)
by_row <- function(x) {
    x <- as.data.frame(x, keep = "id")
    as.matrix(x[order(x$id), setdiff(names(x), "id")])
}

## predictions on an ENUM whose values are the levels in another order, or with one more
D <- design_matrix(~ x + e, d)
b <- c(1, 2, 30, 400)
for (lev in list(c("r", "p", "q"), c("p", "q", "r", "new"), c("new", "r", "q", "p"))) {
    DBI::dbWriteTable(con, "nd", transform(d, e = factor(as.character(e), levels = lev)), overwrite = TRUE)
    R <- design_matrix(D, con, table = "nd")
    same(by_row(R %*% b), as.matrix(D) %*% b, info = toString(lev))
    same(by_row(XtX:::col_compute(XtX:::xtx_design_columns(R[, 3L]))), as.matrix(D)[, 3L], info = toString(lev))
}

## predictions with each column of poly()
b <- c(1, 20, -30, 45, 5, 6)
same(by_row(design_matrix(~ poly(x, 3) + f, con, table = "d") %*% b), as.matrix(design_matrix(~ poly(x, 3) + f, d)) %*% b)

## a scaled design against a response: the scale once for X'y, twice for X'X
D <- design_matrix(~ x + f, d)
R <- design_matrix(~ x + f, con, table = "d")
q <- qr(with(R, w) * R, y = with(R, y))
same(qr.coef(q, with(R, y)), qr.coef(qr(as.matrix(D) * d$w), d$y))

## GROUPING() is an INTEGER, so that a statement has at most 30 keys
m <- as.data.frame(lapply(setNames(nm = paste0("f", 1:33)), function(i) sample(c("a", "b"), 120, TRUE)))
DBI::dbWriteTable(con, "m", m)
same(crossprod(design_matrix(reformulate(names(m)), con, table = "m")), crossprod(design_matrix(reformulate(names(m)), m)))

## every digit of a coefficient; a b overflows and w a is a subnormal number, of 5 bits: the weight goes with b
DBI::dbWriteTable(con, "one", data.frame(x = 1, a = 2 + 2^-20, b = 2^1023, w = 2^-1069))
expect_identical(as.vector(as.matrix(design_matrix(~ 0 + x, con, table = "one") %*% (0.1 + 0.2))), 0.1 + 0.2)
A <- design_matrix(~ 0 + a + b, con, table = "one")
expect_identical(crossprod(A, A * "w")[1L, 2L], (2 + 2^-20) * 2^-46)

## a missing value times a zero coefficient is missing, as in memory
m <- d[c("id", "x", "f")]
m$x[3:5] <- NA
DBI::dbWriteTable(con, "mis", m)
R <- design_matrix(D, con, table = "mis", na.action = na.pass)
expect_identical(is.na(drop(unname(by_row(R %*% c(1, 0, 2, 3))))), is.na(m$x))

## NaN in the input of a variable that R evaluates: the row is dropped, as by model.frame()
m$x[3:5] <- NaN
DBI::dbWriteTable(con, "nan", m)
expect_equal(nrow(suppressMessages(design_matrix(~ floor(x), con, table = "nan"))), nrow(model.matrix(~ floor(x), m)))
## (a function of the column gives NaN in every row, as in memory)
expect_equal(nrow(model.matrix(~ stats::ave(x), m)), 0)
expect_error(suppressMessages(nrow(design_matrix(~ stats::ave(x), con, table = "nan"))), "no complete rows")
test_con_done(con)
