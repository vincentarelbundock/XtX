if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)

## Expressions of with() over remote data, and the rows that they select: the
## values of R.
quiet <- suppressMessages
con <- DBI::dbConnect(duckdb::duckdb())
set.seed(3)
n <- 60L
d <- data.frame(
    y = rnorm(n), x = round(rnorm(n, 5), 3), z = c(NA, runif(n - 2L), NA), k = rep(1:5, length.out = n),
    g = factor(sample(c("b", "a", "c"), n, TRUE), levels = c("c", "a", "b", "unused")),
    t = sample(c("u", "v", NA), n, TRUE), l = rep(c(TRUE, FALSE, NA), length.out = n),
    day = as.Date("2020-01-01") + seq_len(n), stringsAsFactors = FALSE
)
d$day[5:6] <- NA
DBI::dbWriteTable(con, "d", d)
since <- as.Date("2020-02-10")

## ---- rows ----
D <- design_matrix(~ x + k, con, table = "d")
count <- function(column) nrow(D[column, ])
expect_equal(count(quiet(with(D, x > median(x)))), sum(d$x > median(d$x)))
for (e in expression(
    k %in% c(2, 4), t %in% "u", t %in% c("u", NA), z %in% c(NA, d$z[3]), z %in% d$z[4:5], g %in% c("a", "nope"),
    k %in% numeric(), !(k %in% 2:3), k %in% 1 | t %in% "v",
    day > "2020-01-31", day <= as.Date("2020-01-31"), as.Date("2020-01-31") == day, day != since, !(day < since) & k > 2,
    day %in% as.Date(c("2020-01-05", "2021-01-01")), day %in% c("2020-01-05", "2020-1-6"), day >= day, is.na(day) | x > 5
)) {
    ## (only "2020-1-6", which R compares as text, is left to R)
    if (!any(grepl("2020-1-6", deparse(e)))) {
        expect_silent(column <- eval(bquote(with(D, .(e)))), info = deparse(e))
    } else {
        expect_message(column <- eval(bquote(with(D, .(e)))), "Evaluated in R", info = deparse(e))
    }
    expect_equal(count(column), sum(eval(e, d), na.rm = TRUE), info = deparse(e))
}
expect_equal(sum(with(D, (k %in% c(2, 4)) * x)), sum((d$k %in% c(2, 4)) * d$x))

## The same conditions as the `subset` of a fit, in the database.
for (e in expression(day > "2020-01-31", day >= since, day %in% as.Date("2020-01-15"), is.na(day), !(day == since))) {
    m <- eval(bquote(design_matrices(y ~ x, con, table = "d", subset = .(e), engine = "sql")))
    expect_equal(sum(m$y), sum(subset(d, eval(e))$y), info = deparse(e))
}
## A time of day, and strings that are not dates, are left to R.
m <- quiet(design_matrices(y ~ x, con, table = "d", subset = day > as.Date("2020-01-31") + .5))
expect_equal(nrow(m$x), sum(d$day > "2020-01-31", na.rm = TRUE))
expect_error(quiet(design_matrices(y ~ x, con, table = "d", subset = day > "never")), "standard unambiguous format")

## ---- with() ----
expect_equal(sum(quiet(with(D, (x - median(x))^2))), sum((d$x - median(d$x))^2))
expect_equal(quiet(with(D, median(x))), median(d$x))
expect_equal(quiet(with(D, cor(x, k))), cor(d$x, d$k))
expect_equal(sum(quiet(with(D, nchar(t)))), sum(nchar(d$t)))
## (over the rows of the design: a subset, and without missing values)
E <- D[with(D, k > 2), ]
expect_equal(quiet(with(E, median(x))), median(d$x[d$k > 2]))
expect_equal(sum(quiet(with(E, rank(x) * x))), sum(rank(d$x[d$k > 2]) * d$x[d$k > 2]))
E <- design_matrix(~ z, con, table = "d")
expect_equal(quiet(with(E, median(x))), median(d$x[!is.na(d$z)]))
local({
    median <- function(x) x + 1
    expect_equal(sum(with(D, median(x))), sum(d$x + 1))
})

## ---- statistics of base R that have no method for a column ----
y <- with(D, x)
expect_error(mean(D), "colMeans() gives the mean of each column", fixed = TRUE)
expect_error(mean(design_matrix(~x, d)), "colMeans() gives the mean of each column", fixed = TRUE)
expect_error(stats::sd(y), "design_statistic(x, \"sd\")", fixed = TRUE)
expect_error(stats::median(y), "with(D, median(y))", fixed = TRUE)
expect_equal(quiet(with(D, median(x))), median(d$x))
expect_equal(design_statistic(y, "sd"), sd(d$x))
expect_equal(mean(y), mean(d$x))

## ---- plogis() ----
M <- model.matrix(~ x + k, d)
b <- c(-2, .3, .1)
eta <- drop(M %*% b)
p <- plogis(eta)
y <- with(D, y)
s <- design_fuse({
    p <- plogis(D %*% b)
    w <- p * (1 - p)
    list(gradient = crossprod(D, p - y), hessian = crossprod(D, w * D))
})
expect_equal(c(s$gradient), c(crossprod(M, p - d$y)))
expect_equal(unname(s$hessian), unname(crossprod(M, p * (1 - p) * M)))
u <- D %*% b
expect_equal(sum(with(D, plogis(u))), sum(p))
expect_equal(sum(design_fuse({ plogis(D %*% b, 1, 2, lower.tail = FALSE) })), sum(plogis(eta, 1, 2, lower.tail = FALSE)))
expect_error(with(D, plogis(u, log.p = TRUE)), "plogis\\(\\) of a remote column")

DBI::dbDisconnect(con, shutdown = TRUE)
