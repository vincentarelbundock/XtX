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
step <- design_prepare(function(X, b, y) {
    p <- plogis(as.vector(X %*% b))
    w <- p * (1 - p)
    list(gradient = crossprod(X, p - y), hessian = crossprod(X, w * X))
}, D, fixed = list(y = y))
s <- step(b = b)
expect_equal(c(s$gradient), c(crossprod(M, p - d$y)))
expect_equal(unname(s$hessian), unname(crossprod(M, p * (1 - p) * M)))
u <- D %*% b
expect_equal(sum(with(D, plogis(u))), sum(p))
expect_equal(sum(with(D, plogis(u, 1, 2, lower.tail = FALSE))), sum(plogis(eta, 1, 2, lower.tail = FALSE)))
expect_error(with(D, plogis(u, log.p = TRUE)), "plogis\\(\\) of a remote column")

DBI::dbDisconnect(con, shutdown = TRUE)

## Functions of the caller see the values of a column, not the column.
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(x = c(1, 2, 2, 9), g = c("a", "bb", "B", "a"), e = factor(c("u", "u", "V", "V")))
    DBI::dbWriteTable(con, "d", d)
    D <- design_matrix(~ x, con, table = "d")
    values <- function(v) if (inherits(v, "xtx_column")) as.data.frame(v)[[1L]] else v
    ev <- function(e) sort(as.numeric(suppressMessages(values(eval(bquote(with(D, .(e))))))))
    distinct <- function(v) length(unique(v))
    twice <- function(v) if (is.numeric(v)) 2 * v else nchar(v)
    outer <- function(v) twice(v) + 1
    fact <- function(v, k) if (k == 0) v * 0 + 1 else k * fact(v, k - 1)
    for (e in expression(
        distinct(x), twice(x), twice(g), outer(g), fact(x, 3), is.numeric(x), is.numeric(g), length(c(x, 1)), anyDuplicated(x)
    )) {
        expect_equal(ev(e), sort(as.numeric(eval(e, d))), info = deparse(e))
    }
    ## (without such a function, in SQL, with the functions that have a translation)
    p <- function(v) pmin(pnorm(v), 0.9) * ifelse(v > 1, 2, 3)
    expect_silent(z <- with(D, p(x)))
    expect_equal(sort(values(z)), sort(p(d$x)))
    ## (a variable and a function of the caller with the names of functions of R)
    c <- 2
    nchar <- function(v) v + 1
    expect_equal(ev(quote(nchar(x) * c)), sort((d$x + 1) * 2))

    ## The order of text is that of R's locale, and a factor has none.
    old <- Sys.getlocale("LC_COLLATE")
    on.exit(Sys.setlocale("LC_COLLATE", old), add = TRUE)
    for (locale in c("C", "en_US.UTF-8")) {
        if (!nzchar(suppressWarnings(Sys.setlocale("LC_COLLATE", locale)))) next
        for (e in expression(g > "a", g <= "b", "a" < g, !(g >= "b"), g == "a" | g < "B")) {
            expect_equal(ev(e), sort(as.numeric(eval(e, d))), info = paste(locale, deparse(e)))
            m <- suppressMessages(eval(bquote(design_matrices(y ~ x, con, table = "e", subset = .(e))), list(con = {
                DBI::dbWriteTable(con, "e", cbind(d, y = 1:4), overwrite = TRUE)
                con
            })))
            expect_equal(nrow(m$x), sum(eval(e, d)), info = paste("subset", locale, deparse(e)))
        }
    }
    expect_equal(suppressWarnings(sum(with(D, e > "a"), na.rm = TRUE)), 0)

    ## A stored column has its table as long as something reads it.
    tables <- function() {
        invisible(gc())
        invisible(crossprod(design_matrix(~ x, con, table = "d")))
        sum(startsWith(DBI::dbGetQuery(con, "SELECT table_name FROM duckdb_tables()")$table_name, "xtx_mat"))
    }
    for (i in 1:5) v <- with(D, x * i, compute = TRUE)
    kept <- D[v > 5, ]
    scaled <- D * v
    rm(v)
    expect_true(tables() >= 1L)
    expect_equal(unname(crossprod(kept)), crossprod(cbind(1, d$x)[d$x > 1, ]))
    expect_equal(unname(crossprod(scaled)), crossprod(cbind(1, d$x) * 5 * d$x))
    rm(kept, scaled)
    expect_equal(tables(), 0L)
})

## factor(x) has the values of all rows, as in model.frame().
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(x = c(1, 2, 3, NA), i = c(1L, 1L, 2L, 3L), k = c(1, 1, 2, 3), s = c("a", "a", "b", "c"))
    d$e <- factor(c("u", "u", "V", "W"), levels = c("u", "V", "W", "Z"))
    DBI::dbWriteTable(con, "d", d)
    for (f in c(~ x + factor(i), ~ x + factor(k), ~ x + factor(s), ~ x + factor(e), ~ x + e, ~ x + s, ~ x + as.factor(i))) {
        D <- design_matrix(f, con, table = "d")
        M <- model.matrix(f, d)
        expect_identical(colnames(D), colnames(M), info = deparse(f))
        expect_equal(crossprod(D), crossprod(M), info = deparse(f))
    }
})

## Scale some columns of a design by a vector made in it.
local({
    d <- data.frame(x = c(1, 2, 4), z = c(3, 1, 0), y = c(1, 0, 2))
    D <- design_matrix(~ x + z, d)[, 1:2]
    y <- d$y
    r <- drop(y - as.matrix(D) %*% c(1, 2))
    out <- local({
        e <- y - D %*% c(1, 2)
        crossprod(drop(e) * D)
    })
    expect_equal(out, crossprod(r * as.matrix(D)), check.attributes = FALSE)
})

## A fit drops levels lost to response omission. A standalone design keeps them.
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(i = 1:3, y = c(1, 2, NA), g = letters[1:3], e = factor(letters[1:3]),
                    z = c(FALSE, TRUE, NA), x = c(1e-20, 1, 1e308))
    DBI::dbWriteTable(con, "d", d)
    for (f in list(y ~ factor(g), y ~ factor(i), y ~ factor(e))) {
        expect_identical(colnames(design_matrices(f, con, table = "d")$x), colnames(design_matrices(f, d)$x))
        expect_identical(colnames(design_matrix(f, con, table = "d", na.action = na.omit)),
                         colnames(design_matrix(f, d, na.action = na.omit)))
    }

    D <- design_matrix(~ i, con, table = "d")
    read <- function(col) {
        a <- as.data.frame(col, keep = "i")
        a[order(a$i), 2L]
    }
    expect_equal(as.logical(read(with(D, z | NaN))), d$z | NaN)
    expect_equal(as.logical(read(with(D, NaN & z))), NaN & d$z)
    expect_equal(read(with(D, log1p(x))), log1p(d$x))
    v <- with(D, x)
    want <- d$x
    for (i in 1:6) {
        v <- log1p(v)
        want <- log1p(want)
    }
    expect_true(nchar(unclass(v)$sql) < 3000L)
    expect_equal(read(v), want)
    for (fn in c("pmin", "pmax")) {
        col <- do.call(XtX:::xtx_with_functions()[[fn]], rep(list(with(D, y)), 12))
        expect_true(nchar(unclass(col)$sql) < 3000L)
        expect_equal(read(col), d$y)
    }
    expect_equal(read(with(D, pmin(y, 0, x))), with(d, pmin(y, 0, x)))
    expect_equal(read(with(D, pmax(0, z, y))), with(d, pmax(0, z, y)))
})
