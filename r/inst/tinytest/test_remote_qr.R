## qr() of remote designs: against exact solutions shared with the Python
## package (inst/golden/qr_remote.csv, written by qr_remote.py), with the
## numbers of statements, and the edge cases of the factor.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")

dir <- system.file("golden", package = "XtX")
d <- read.csv(file.path(dir, "qr_remote_data.csv"))
cases <- read.csv(file.path(dir, "qr_remote.csv"), colClasses = "character")
numbers <- function(s) as.numeric(replace(s <- strsplit(s, " ")[[1L]], s == "NA", NA))

con <- test_con()
DBI::dbWriteTable(con, "d", d)
log <- new.env()
op <- options(xtx.sql_log = log)
## the value of an expression, and the number of statements it sends
sent <- function(expr) {
    log$sql <- NULL
    value <- expr
    list(value = value, n = length(log$sql))
}

for (i in seq_len(nrow(cases))) {
    k <- cases[i, ]
    fml <- as.formula(k$formula)
    D <- design_matrix(fml, con, table = "d")
    e <- d
    if (nzchar(k$filter)) {
        D <- D[with(D, z > 0), ]
        e <- subset(e, z > 0)
    }
    y <- list(y = "y", y2 = "y2")
    w <- rep(1, nrow(e))
    if (nzchar(k$scale)) {
        D <- with(D, w) * D
        y <- list(y = DBI::SQL("w * y"), y2 = DBI::SQL("w * y2"))
        w <- e$w
    }
    invisible(colnames(D)) # (the levels of the factors are read once)
    q <- sent(qr(D))
    expect_equal(q$n, as.integer(k$qr), info = k$name)
    q <- q$value
    expect_equal(q$rank, as.integer(k$rank), info = k$name)
    expect_equal(q$pivot, numbers(k$pivot), info = k$name)
    ## the columns lm() keeps, and their order
    mf <- model.frame(fml, e)
    s <- w[match(rownames(mf), rownames(e))]
    lm <- lm.fit(model.matrix(fml, mf) * s, seq_along(s))
    expect_equal(q$rank, lm$rank, info = k$name)
    expect_equal(q$pivot, lm$qr$pivot, info = k$name)
    for (v in names(y)) {
        b <- sent(qr.coef(q, y[[v]]))
        expect_equal(as.vector(b$value), numbers(k[[v]]), tolerance = 1e-7, info = paste(k$name, v))
        ## (2 to 4 statements when the coefficients are refined from the rows)
        expect_true(if (k$coef == "1") b$n == 1L else b$n %in% 2:4, info = paste(k$name, v))
    }
}

## A year and its square: X'X alone leaves 4 digits. The last coefficient
## does not depend on the origin of the year.
set.seed(3)
e <- data.frame(year = sample(1990:2019, 20000, TRUE) + 0)
e$y <- 0.3 * e$year - 0.01 * (e$year - 2005)^2 + rnorm(20000)
DBI::dbWriteTable(con, "dy", e)
b <- qr.coef(qr(design_matrix(~ year + I(year^2), con, table = "dy")), "y")
b2 <- coef(lm(y ~ year + I(year^2), transform(e, year = year - 2005)))
expect_equal(b[[3]], b2[[3]], tolerance = 1e-10)

## A response with a missing value has no coefficients, also when they are
## refined from the rows (z + f:far cannot be centered).
DBI::dbWriteTable(con, "dm", transform(d, ym = replace(y, 3, NA)))
q <- qr(design_matrix(~ z + f:far, con, table = "dm"))
b <- unclass(qr.coef(q, c("ym", "y")))
expect_true(all(is.na(b[, 1])))
expect_equal(as.vector(b[, 2]), numbers(cases$y[cases$name == "not_centered"]), tolerance = 1e-7)

## With the response, X'y comes from the scan of X'X, for qr.qty() too.
D <- design_matrix(~ x + f, con, table = "d")
q <- qr(D, y = with(D, y))
b <- sent(qr.qty(q, with(D, y)))
expect_equal(b$n, 0L)
expect_equal(as.vector(b$value), as.vector(qr.qty(qr(D), "y")))
## The response is given to qr() as to qr.coef(): column names or SQL too.
for (y in list("y", c("y", "x"), DBI::SQL("y * 2"))) {
    q <- qr(D, y = y)
    b <- sent(qr.coef(q, y))
    expect_equal(b$n, 0L)
    expect_equal(b$value, qr.coef(qr(D), y), tolerance = 1e-10)
}
expect_equal(sent(qr.coef(qr(D, y = "y"), with(D, y)))$n, sent(qr(D))$n)
expect_error(qr(D, y = "yy"), "no column `yy`")
expect_error(qr(D, y = d$y), "must name columns of its data")

## Rank 0: no columns of Q.
q <- qr(design_matrix(~ 0 + zero, con, table = "d"))
expect_equal(q$rank, 0L)
expect_error(qr.Q(q), "rank of the design is 0")

## Squares that underflow are an error, not a column of zeros.
DBI::dbWriteTable(con, "du", transform(d, tiny = z * 1e-200))
expect_error(qr(design_matrix(~ tiny + x, con, table = "du")), "underflow")

## A combination of nearly equal columns is dropped, as in memory (test_qr.R).
for (k in c(104729, 57, 31)) {
    m <- cumsum((seq_len(401) * k) %% 101 - 50)
    dn <- data.frame(price = (100 + m / 1e5)[-1], lagged = (100 + m / 1e5)[-401])
    dn$change <- dn$price - dn$lagged
    DBI::dbWriteTable(con, "dn", dn, overwrite = TRUE)
    for (f in c(~ price + lagged + change, ~ 0 + lagged + change + price)) {
        expect_equal(qr(design_matrix(f, con, table = "dn"))$pivot, qr(model.matrix(f, dn))$pivot)
        expect_equal(qr(design_matrix(f, con, table = "dn"))$rank, ncol(model.matrix(f, dn)) - 1L)
    }
}

## Powers of a variable, whose X'X has few digits left, or none: the rank, the
## standard errors and the residuals are those of lm().
set.seed(5)
dp <- data.frame(x = runif(300, 3, 4), y = rnorm(300))
DBI::dbWriteTable(con, "dp", dp)
for (k in 5:7) {
    f <- reformulate(c("x", sprintf("I(x^%d)", 2:k)), "y")
    X <- model.matrix(f, dp)
    q0 <- qr(X)
    i <- seq_len(q0$rank)
    D <- design_matrix(f, con, table = "dp")
    for (q in list(qr(D), qr(D[, seq_len(ncol(D))]))) {
        expect_equal(q$pivot, q0$pivot, info = k)
        expect_equal(q$rank, q0$rank, info = k)
        expect_equal(chol2inv(qr.R(q)[i, i]), chol2inv(qr.R(q0)[i, i]), tolerance = 1e-6, info = k)
        b <- qr.coef(q, "y")
        b[is.na(b)] <- 0
        expect_equal(sum((dp$y - X %*% b)^2), sum(qr.resid(q0, dp$y)^2), tolerance = 1e-8, info = k)
    }
}

## Large shifts must preserve every term, including slopes without main effects.
set.seed(1)
n <- 3000
dd <- data.frame(age = 50 + 10 * rnorm(n), z = runif(n), off = 1e8 + rnorm(n),
                 f = sample(letters[1:4], n, TRUE), y = rnorm(n), w = runif(n, .5, 2))
for (offset in c(1e4, 1e8, 1.7e9)) {
    dd$ts <- offset * (1 + dd$z / 50)
    DBI::dbWriteTable(con, "epoch", dd, overwrite = TRUE)
    for (fm in list(~age + age:ts, ~ts + age:ts, ~f/age/ts, ~f/off/ts, ~off + off:ts,
                    ~0 + age + age:ts, ~f * ts, ~ts + I(ts^2), ~z + f)) {
        D <- design_matrix(fm, con, table = "epoch")
        for (weighted in c(FALSE, TRUE)) {
            info <- paste(deparse(fm), offset, weighted)
            a <- if (weighted) dd$w else 1
            X <- model.matrix(fm, dd) * a
            v <- dd$y * a
            ref <- qr(X)
            q <- qr(if (weighted) with(D, w) * D else D)
            response <- if (weighted) DBI::SQL("w * y") else "y"
            b <- as.vector(qr.coef(q, response))
            if (ref$rank == ncol(X)) {
                expect_equal(as.vector(solve(q, response)), as.vector(qr.coef(ref, v)), tolerance = 1e-6, info = info)
            }
            i <- seq_len(ref$rank)
            Q <- X[, ref$pivot[i], drop = FALSE] %*% backsolve(qr.R(q)[i, i], diag(ref$rank))
            expect_equal(unname(rowSums(Q^2)), unname(rowSums(qr.Q(ref)[, i]^2)), tolerance = 1e-6, info = info)
            expect_equal(q$pivot, ref$pivot, info = info)
            expect_equal(q$rank, ref$rank, info = info)
            expect_equal(b, as.vector(qr.coef(ref, v)), tolerance = 1e-6, info = info)
            b[is.na(b)] <- 0
            expect_equal(as.vector(v - drop(X %*% b)), as.vector(qr.resid(ref, v)), tolerance = 1e-7, info = info)
        }
    }
}

options(op)
test_con_done(con)
