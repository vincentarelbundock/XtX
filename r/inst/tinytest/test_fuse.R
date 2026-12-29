## design_fuse() (R/fuse.R, core/fuse.c): the results of the operations called
## one by one, with fewer queries.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

## in memory: the values, in order
D <- design_matrix(~ wt + factor(cyl), mtcars)
z <- design_fuse(b = crossprod(D), a = crossprod(D, mtcars$mpg), one = 1)
expect_identical(z, list(b = crossprod(D), a = crossprod(D, mtcars$mpg), one = 1))
local({
    here <- 3
    expect_identical(design_fuse(x = here, y = here + 1), list(x = 3, y = 4))
})
expect_identical(design_fuse(a = NULL, b = 2), list(a = NULL, b = 2))
expect_identical(length(design_fuse()), 0L)
expect_error(design_fuse(crossprod(D)), "Name each argument")
expect_error(design_fuse(a = 1, 2), "Name each argument")
expect_error(design_fuse(a = 1, a = 2), "unique")
expect_error(design_fuse(a = 1, b = stop("this one"), c = stop("not this one")), "this one")
expect_null(XtX:::xtx_fusing$todo)

if (!requireNamespace("duckdb", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
con <- test_con()
set.seed(5)
n <- 600
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    w = runif(n),
    yr = sample(1:5, n, TRUE),
    f = sample(letters[1:4], n, TRUE),
    id = sample(1:80, n, TRUE)
)
d$x[5:9] <- NA
d$z[20:22] <- NA
DBI::dbWriteTable(con, "d", d)
log <- new.env()
op <- options(xtx.sql_log = log)
queries <- function(expr) {
    log$sql <- NULL
    force(expr)
    log$sql
}
D <- design_matrix(~ x + factor(yr) + f, con, table = "d", na.action = na.omit)
D0 <- design_matrix(~x, con, table = "d", na.action = na.omit)
y <- with(D, y)
z <- with(D, z) # has missing values
w <- with(D, w)
g <- design_groups(D, "id")
h <- design_groups(D, "yr")
nan <- with(D, ifelse(y > 2, NaN, y))
none <- D[with(D, y > 100), ]
ops <- expression(
    xtx = crossprod(D),
    xty = crossprod(D, y),
    xtwx = crossprod(D, w * D),
    xtwy = crossprod(D, w * y),
    yz = crossprod(D, cbind(y, z)),
    zz = crossprod(cbind(y, z)),
    ss = sum(y^2),
    m = mean(y),
    mz = mean(z, na.rm = TRUE),
    r = range(y),
    rnan = max(nan),
    snan = sum(nan),
    mnan = min(nan, na.rm = TRUE),
    cs = colSums(D),
    cm = colMeans(cbind(y, w)),
    s1 = design_statistic(D, "sum", by = g),
    s2 = design_statistic(D, "mean", by = g, weights = w),
    s3 = design_statistic(D, "sum", by = h),
    s4 = design_statistic(cbind(y, w), "sum", by = g),
    s5 = design_statistic(cbind(y, z), "mean", by = g),
    p = design_products(D, y = y, w = w, outputs = c("xtx", "yty", "xtwy", "ytwy")),
    small = crossprod(D0),
    small2 = crossprod(D0, with(D0, y)),
    empty = crossprod(none),
    empty2 = colSums(none),
    ss2 = sum((y - mean(y))^2),
    lazy = nrow(D %*% rep(1, ncol(D))),
    any = any(y > 100),
    nas = sum(is.na(z))
)
alone <- lapply(ops, function(e) eval(e))
fuse <- function(names) do.call(design_fuse, as.list(ops[names]))
for (k in 1:25) {
    pick <- if (k == 1) names(ops) else sample(names(ops), sample(2:8, 1))
    expect_equal(fuse(pick), alone[pick], tolerance = 1e-9, info = paste(pick, collapse = " "))
}
expect_null(XtX:::xtx_fusing$todo)

## one statement for the operations on the same rows, and each sum once
one <- function(names) {
    q <- queries(fuse(names))
    expect_identical(length(q), 1L, info = paste(names, collapse = " "))
    q[1L]
}
sql <- one(c("xtx", "xty", "ss", "cs", "xtwx", "xtwy", "m"))
sums <- strsplit(sub(" FROM b.*", "", sub(".*\\) SELECT (__xtx_r[0-9]+, )*", "", sql)), " AS __xtx_a[0-9]+(, )?")[[1L]]
expect_identical(anyDuplicated(sums), 0L)
expect_identical(sum(sums == "count(*)"), 1L)
one(c("r", "m", "ss", "zz", "nas"))
one("p")
one(c("p", "xtx", "xty"))
## other rows, other groups: other statements
expect_identical(length(queries(fuse(c("xtx", "small")))), 2L)
expect_identical(length(queries(fuse(c("xtx", "xty", "small", "small2")))), 2L)
expect_identical(length(queries(fuse(c("s4", "xtx", "xty")))), 2L)

## a query that fails: the error of the first expression, and nothing stays pending
bad <- with(D, y)
bad <- structure(c(list(), unclass(bad)), class = class(bad))
bad$sql <- "CAST(s.f AS DOUBLE)"
expect_error(sum(bad))
expect_error(design_fuse(a = crossprod(D), b = sum(bad), c = sum(y)), "onver")
expect_null(XtX:::xtx_fusing$todo)
expect_equal(length(XtX:::xtx_fusing$pending), 0L)
v <- design_fuse(a = crossprod(D), b = tryCatch(sum(bad), error = function(e) "caught"), c = sum(y))
expect_equal(v, list(a = alone$xtx, b = "caught", c = sum(y)))

## one inside of another, more than the depth, two connections
v <- design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y))
expect_equal(v, list(a = list(p = alone$xtx, q = sum(y)), b = alone$xty))
expect_identical(length(queries(design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y)))), 1L)
many <- lapply(1:120, function(i) bquote(sum(y * .(i))))
names(many) <- paste0("v", 1:120)
expect_equal(unlist(do.call(design_fuse, many), use.names = FALSE), sum(y) * 1:120)
con2 <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con2, "d", d[1:50, ])
D2 <- design_matrix(~ x + factor(yr) + f, con2, table = "d", na.action = na.omit)
expect_equal(design_fuse(a = crossprod(D), b = crossprod(D2)), list(a = alone$xtx, b = crossprod(D2)))

## the plan (C): what is not one of the two forms is left alone
fusible <- function(q) .Call(XtX:::C_xtx_c_sql_fusible, q)
from <- "FROM (SELECT * FROM d) AS s WHERE TRUE"
expect_true(fusible(paste("SELECT SUM(s.x) AS a", from)))
expect_true(fusible(paste("SELECT s.f AS g, COUNT(*) - COUNT(s.x) AS a", from, "GROUP BY ALL")))
for (q in c(
    "SELECT 1 AS a",
    "",
    "SELECT SUM(x) AS a FROM d",
    "SELECT (SUM(s.x AS a",
    paste("SELECT s.x AS a", from),
    paste("SELECT SUM(s.x)", from),
    paste("SELECT SUM(DISTINCT s.x) AS a", from),
    paste("SELECT SUM(s.x) / 2 AS a", from),
    paste("SELECT SUM(SUM(s.x)) OVER () AS a", from),
    paste("SELECT SUM(random()) AS a", from),
    paste("SELECT SUM(s.x) AS a", from, "LIMIT 1"),
    paste("SELECT SUM(s.x) AS a", from, "GROUP BY s.f HAVING SUM(s.x) > 1"),
    paste("SELECT SUM(s.x) AS a /* note */", from),
    paste("SELECT APPROX_COUNT_DISTINCT(s.x) AS a", from),
    paste("SELECT DISTINCT s.f AS a", from),
    paste("SELECT s.f AS g, SUM(s.x) AS a", from)
)) {
    expect_false(fusible(q), info = q)
}
plan <- function(...) .Call(XtX:::C_xtx_c_sql_fuse, c(...), rep(list(integer()), ...length()))
## text is not numbers: its smallest value is not taken again by the host, whose order may differ
q <- c(paste("SELECT MIN(s.f) AS a", from), paste("SELECT s.yr AS __xtx_c1, SUM(s.x) AS a", from, "GROUP BY ALL"))
expect_true(all(is.na(.Call(XtX:::C_xtx_c_sql_fuse, q, rep(list(5L), 2))[[1L]])))
q[1L] <- paste("SELECT MIN(CAST(s.x AS DOUBLE)) AS a", from)
expect_identical(sum(!is.na(.Call(XtX:::C_xtx_c_sql_fuse, q, rep(list(5L), 2))[[1L]])), 1L)
## a lookup table is joined only where it is used
join <- "FROM (SELECT s.*, l.v AS __xtx_lk FROM (SELECT * FROM d) AS s LEFT JOIN t AS l ON (s.id) = l.k) AS s"
join <- paste(join, "WHERE TRUE")
q <- plan(
    paste("SELECT s.id AS g, SUM(s.x) AS a", join, "GROUP BY ALL"),
    paste("SELECT s.id AS g, SUM(s.y) AS a", from, "GROUP BY ALL"),
    paste("SELECT SUM(s.__xtx_lk) AS a", join),
    paste("SELECT SUM(s.y) AS a", from)
)[[1L]]
expect_identical(grepl("LEFT JOIN", q), c(FALSE, TRUE))
## a source that has a column twice is left alone
twice <- "FROM (SELECT s.*, 1 AS a FROM (SELECT s.*, 2 AS a FROM (SELECT * FROM d) AS s) AS s) AS s WHERE TRUE"
expect_true(all(is.na(plan(paste("SELECT SUM(s.a) AS a", twice), paste("SELECT SUM(s.x) AS a", from))[[1L]])))
## x * y and y * x, another filter
q <- plan(paste("SELECT SUM(s.x * s.y) AS a", from), paste("SELECT SUM(s.y * s.x) AS b", from))[[1L]]
expect_identical(length(gregexpr("sum", q)[[1L]]), 1L)
q <- plan(paste("SELECT SUM(s.x) AS a", from), paste("SELECT SUM(s.x) AS a", from, "AND s.y > 0"))[[1L]]
expect_true(all(is.na(q)))

options(op)
DBI::dbDisconnect(con2, shutdown = TRUE)
