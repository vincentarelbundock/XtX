## The exported functions that fitting code is written with (xtx.fit uses
## no internal function of XtX): col_math(), col_pmin() and col_pmax(checked
## = FALSE), crossprod() with weights and a response, qr(D, y =),
## xtx_c_key(), is.na() of a key, the unexported design_group_sums(), and
## the remote frame. In memory and on DuckDB, against base R.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

same <- function(a, b, tol = 1e-10) isTRUE(all.equal(as.vector(a), as.vector(b), tolerance = tol))

set.seed(31)
n <- 200
d <- data.frame(
    id = seq_len(n),
    y = rnorm(n),
    x = rnorm(n),
    w = runif(n, 0.5, 2),
    f = factor(sample(letters[1:4], n, TRUE)),
    a = sample(1:12, n, TRUE),
    b = sample(c("u", "v", "w"), n, TRUE),
    stringsAsFactors = FALSE
)
d$a[c(3, 50)] <- NA
D <- design_matrix(y ~ x + f, d)

## ---- col_math(), col_pmin(), col_pmax() ----
u <- seq(-2, 2, length.out = 21)
expect_identical(col_math(u, "pnorm"), pnorm(u))
expect_identical(col_math(plogis(u), "qnorm"), qnorm(plogis(u)))
expect_identical(col_math(u, "dnorm"), dnorm(u))
expect_identical(col_math(u, "pcauchy"), pcauchy(u))
expect_identical(col_math(exp(u), "log_positive"), log(exp(u)))
expect_error(col_math(u, "nope"))
expect_identical(col_ifelse(c(TRUE, NA, FALSE), 1, 2, missing = 9), c(1, 9, 2))
expect_error(col_math(D, "pnorm"), "not a column")
expect_identical(col_pmax(u, 0, checked = FALSE), pmax(u, 0))
expect_identical(col_pmin(u, 0, checked = FALSE), pmin(u, 0))
expect_identical(col_pmax(c(1, NA), 0), pmax(c(1, NA), 0))
expect_error(col_pmax(u, 0, checked = NA))

## ---- X'WX, X'Wy and y'Wy together (moments(), in helpers.R) ----
m <- moments(D, d$y, d$w)
X <- as.matrix(D)
## Computed together, X'WX is that of crossprod() alone and X'Wy that of the
## dense matrix, to rounding (one product may serve both, and sum in another
## order): on numeric, factor (treatment and sum contrasts) and mixed
## designs, with and without weights and an intercept.
dz <- data.frame(
    y = rnorm(5000),
    z1 = rnorm(5000),
    z2 = rnorm(5000) + 1e3,
    f1 = factor(sample(30, 5000, TRUE)),
    f2 = factor(sample(4, 5000, TRUE)),
    w = runif(5000, 0, 2)
)
for (f in list(y ~ z1 + z2, y ~ z1 * f1 + f2, y ~ (z1 + z2) * f2 + f1, y ~ 0 + f1 + z1:f2, y ~ f1:f2)) {
    for (ca in list(NULL, list(f1 = "contr.sum", f2 = "contr.helmert"))) {
        Dz <- design_matrix(f, dz, contrasts.arg = ca[intersect(names(ca), all.vars(f))])
        Xz <- as.matrix(Dz)
        for (wz in list(NULL, dz$w)) {
            mz <- moments(Dz, dz$y, wz)
            ref <- if (is.null(wz)) crossprod(Dz) else crossprod(Dz, wz * Dz)
            expect_true(same(mz$xtx, ref, 1e-13))
            expect_identical(attributes(mz$xtx), attributes(ref))
            expect_true(same(mz$xty, crossprod(Xz, (wz %||% 1) * dz$y), 1e-13))
            expect_identical(dimnames(mz$xty), list(colnames(Dz), NULL))
        }
    }
}
## integer responses and weights are those as doubles (their products
## would overflow as integers): unweighted, weighted, mixed, missing, and
## a first product w z that overflows
d3 <- data.frame(x = 1:3, y = 100000L + 1:3)
D3 <- design_matrix(y ~ x, d3)
dbl <- function(v) if (is.null(v)) NULL else as.double(v)
for (a in list(
    list(d3$y, NULL),
    list(d3$y, c(2L, 50000L, 1L)),
    list(dbl(d3$y), c(2L, 50000L, 1L)),
    list(d3$y, c(2, 5e4, 1)),
    list(c(NA, 2L, 3L), 1:3),
    list(d3$y, c(1L, NA, 2L)),
    list(c(50000L, 2L, 1L), c(50000L, 1L, 1L))
)) {
    y3 <- a[[1]]
    w3 <- a[[2]]
    expect_silent(crossprod(D3, y3))
    expect_identical(crossprod(D3, y3), crossprod(D3, dbl(y3)))
    if (!is.null(w3)) {
        expect_silent(crossprod(w3 * D3, y3))
        expect_identical(crossprod(D3, weights = w3), crossprod(D3, weights = dbl(w3)))
        expect_identical(crossprod(w3 * D3, y3), crossprod(dbl(w3) * D3, dbl(y3)))
    }
}
## a row of zero weight and huge finite response adds nothing; a missing or
## infinite response stays, whatever its weight (named or plain vectors)
D1 <- design_matrix(~1, data.frame(a = 1:3))
for (nm in c(FALSE, TRUE)) {
    v <- function(x) if (nm) setNames(x, letters[seq_along(x)]) else x
    m1 <- moments(D1, v(c(1, 3, 1e200)), c(1, 1, 0))
    expect_equal(unlist(m1, use.names = FALSE), c(2, 4, 10))
    for (bad in c(Inf, NA)) {
        expect_true(all(is.na(moments(D1, v(c(1, 3, bad)), c(1, 1, 0))[c("xty", "yty")])))
    }
}
yb <- dz$y
yb[1] <- 1e-60
expect_equal(moments(Dz, yb, dz$w)$xty, crossprod(Dz, dz$w * yb), tolerance = 1e-13)

keep <- d$x > 0
ok <- !is.na(d$a)

## ---- remote: the same on DuckDB ----
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(y ~ x + f, con, table = "d")
    yr <- design_column(R, "y")
    wr <- design_column(R, "w")
    xr <- design_column(R, "x")
    ## col_math(), unchecked extremes
    expect_true(same(sum(col_math(xr, "pnorm")), sum(pnorm(d$x))))
    expect_true(same(sum(col_math(xr, "dnorm")), sum(dnorm(d$x))))
    expect_true(same(sum(col_math(exp(xr), "log_positive")), sum(d$x)))
    ## expm1() near zero, both signs, as R (not exp(x) - 1); a number times a logical column
    tiny <- xr * 1e-10
    expect_true(same(sum(expm1(tiny)), sum(expm1(d$x * 1e-10)), 1e-12))
    expect_true(same(sum(-expm1(-exp(xr))), sum(-expm1(-exp(d$x)))))
    expect_true(same(sum(2 * (xr > 0) + is.na(xr)), 2 * sum(d$x > 0)))
    expect_true(same(sum((xr > 0) + (xr < 1)), sum((d$x > 0) + (d$x < 1))))
    ## col_ifelse(missing =): a value where the test is missing
    tn <- col_ifelse(xr > 0, NA, xr) > -1
    expect_true(same(sum(col_ifelse(tn, 1, 0, missing = 0)), sum(d$x <= 0 & d$x > -1)))
    expect_true(same(sum(col_ifelse(tn, 1, 0, missing = 5)), sum(d$x <= 0 & d$x > -1) + 5 * sum(d$x > 0)))
    expect_true(same(sum(col_pmax(xr, 0, checked = FALSE)), sum(pmax(d$x, 0))))
    expect_true(same(sum(col_pmin(xr, 0, checked = FALSE)), sum(pmin(d$x, 0))))
    ## the moments
    mr <- moments(R, yr, wr)
    for (k in names(m)) expect_true(same(mr[[k]], m[[k]], 1e-8), info = k)
    ## the weighted products of the scan, as in memory: a zero weight on a
    ## huge response or column adds nothing (0 * Inf is NaN), a tiny weight
    ## its representable product; missing weights (NULL or NaN) make the
    ## sums missing, and a NaN sum is not read as 0
    dh <- data.frame(
        y = c(1, 3, 1e200),
        x = c(1, 2, 1e200),
        w = c(1, 1, 0),
        t = c(1, 1, 1e-300),
        n = c(1, NA, 1),
        u = c(Inf, -Inf, 1)
    )
    DBI::dbWriteTable(con, "dh", dh)
    DBI::dbExecute(con, "ALTER TABLE dh ADD COLUMN nan DOUBLE")
    DBI::dbExecute(con, "UPDATE dh SET nan = CASE WHEN y = 3 THEN CAST('NaN' AS DOUBLE) ELSE 1 END")
    for (f in list(y ~ 1, y ~ x)) {
        Rh <- design_matrix(f, con, table = "dh")
        Mh <- design_matrix(f, dh)
        for (wn in c("w", "t")) {
            mr <- moments(Rh, design_column(Rh, "y"), design_column(Rh, wn))
            mm <- moments(Mh, dh$y, dh[[wn]])
            for (k in c("xtx", "xty", "yty")) {
                expect_true(same(mr[[k]], mm[[k]], 1e-14), info = paste(wn, k))
            }
        }
        for (wn in c("n", "nan")) {
            mr <- moments(Rh, design_column(Rh, "y"), design_column(Rh, wn))
            expect_true(is.na(mr$yty) && all(is.na(mr$xty)), info = wn)
        }
    }
    expect_identical(as.vector(moments(Rh, design_column(Rh, "y"), design_column(Rh, "w"))$yty), 10)
    Ru <- design_matrix(y ~ 1, con, table = "dh")
    mu <- moments(Ru, design_column(Ru, "u"))
    expect_true(is.nan(mu$xty[1L]) && mu$yty == Inf)
    ## an extreme product in range with its weight: x z = 2^-1040 (subnormal,
    ## exact) times w = 2^1020 is 2^-20, as X'(w z) in memory (not w x first: Inf)
    de <- data.frame(z = 2^-1060, x = 2^20, w = 2^1020)
    DBI::dbWriteTable(con, "de", de)
    Re <- design_matrix(z ~ 0 + x, con, table = "de")
    me <- moments(Re, design_column(Re, "z"), design_column(Re, "w"))
    expect_identical(as.vector(me$xty), 2^-20)
    expect_identical(as.vector(me$xty), as.vector(crossprod(design_matrix(z ~ 0 + x, de), de$w * de$z)))
    ## an infinite weight on a product that underflows (x x = 0): weight
    ## first, (w x) x = Inf, as in memory (not 0 * Inf)
    dn <- data.frame(x = 1e-200, w = Inf, y = 1e-200)
    DBI::dbWriteTable(con, "dn", dn)
    Rn <- design_matrix(y ~ 0 + x, con, table = "dn")
    mn <- moments(Rn, design_column(Rn, "y"), design_column(Rn, "w"))
    mm <- moments(design_matrix(y ~ 0 + x, dn), dn$y, dn$w)
    for (k in c("xtx", "xty", "yty")) {
        expect_identical(as.vector(mn[[k]]), as.vector(mm[[k]]), info = k)
    }
    expect_identical(as.vector(mn$xtx), Inf)
    ## a design column that rounded to 0 stays 0: a = b = 2^-600, a:b = 0 in
    ## memory, so X'Wy is 0 with y = 2^800, w = 2^-100 (not a b y w = 2^-500)
    dz0 <- data.frame(a = 2^-600, b = 2^-600, y = 2^800, w = 2^-100)
    DBI::dbWriteTable(con, "dz0", dz0)
    Rz0 <- design_matrix(y ~ 0 + a:b, con, table = "dz0")
    mz0 <- moments(Rz0, design_column(Rz0, "y"), design_column(Rz0, "w"))
    mm <- moments(design_matrix(y ~ 0 + a:b, dz0), dz0$y, dz0$w)
    expect_identical(c(as.vector(mz0$xtx), as.vector(mz0$xty)), c(0, 0))
    expect_identical(c(as.vector(mm$xtx), as.vector(mm$xty)), c(0, 0))
    ## a zero weight on an interaction column that overflows (x u = Inf): NaN,
    ## as in memory, not 0 (the factors are finite)
    di <- data.frame(x = 1e200, u = 1e200, w = 0, y = 1)
    DBI::dbWriteTable(con, "di", di)
    Ri <- design_matrix(y ~ 0 + x:u, con, table = "di")
    mi <- moments(Ri, design_column(Ri, "y"), design_column(Ri, "w"))
    mm <- moments(design_matrix(y ~ 0 + x:u, di), di$y, di$w)
    expect_true(is.nan(mi$xtx[1L]) && is.nan(mi$xty[1L]) && is.nan(mm$xtx[1L]) && is.nan(mm$xty[1L]))
    mi <- moments(Ri, design_column(Ri, "y"), design_column(Ri, "w") + 1)
    expect_identical(c(mi$xtx[1L], mi$xty[1L]), c(Inf, Inf))
    ## a table emptied after the design: the sums of no rows are 0
    DBI::dbWriteTable(con, "d0", data.frame(y = c(1, 2), x = c(2, 3), w = c(1, 2)))
    R0 <- design_matrix(y ~ x, con, table = "d0")
    DBI::dbExecute(con, "DELETE FROM d0")
    m0 <- moments(R0, design_column(R0, "y"), design_column(R0, "w"))
    expect_true(all(unlist(m0) == 0))
    ## qr(D, y =): X'y from the same scan, the same coefficients
    q <- qr(R, y = yr)
    expect_true(same(qr.coef(q, yr), coef(lm(y ~ x + f, d)), 1e-8))
    expect_true(same(qr.coef(qr(R), yr), coef(lm(y ~ x + f, d)), 1e-8))
    ## (the message names what a user can write, and it works: xtx#yxcr)
    expect_error(qr(R, y = d$y), "`y` must name columns of its data", fixed = TRUE)
    expect_true(same(qr.coef(qr(R, y = "y"), yr), coef(lm(y ~ x + f, d)), 1e-8))
    expect_true(same(qr.coef(qr(R, y = with(R, y)), yr), coef(lm(y ~ x + f, d)), 1e-8))
    ## is.na() of a key takes columns of any type, variable by variable
    kr <- xtx_c_key(R, "a")
    okr <- !is.na(kr)
    expect_equal(sum(okr), sum(ok))
    kb <- xtx_c_key(R, c("b", "a", "x"))
    nab <- is.na(kb)
    expect_identical(dim(nab)[2L], 3)
    expect_equal(sum(nab[, 1L]), 0)
    expect_equal(sum(nab[, 2L]), sum(is.na(d$a)))
    expect_equal(sum(nab[, 3L]), 0)

    ## ---- xtx_frame_remote(), the remote frame of design_matrices() ----
    d$lg <- d$x > 0
    d$dt <- as.Date("2020-01-01") + seq_len(n)
    d$s1 <- rbinom(n, 5, 0.4)
    d$s2 <- 5 - d$s1
    d$fz <- factor(sample(c("no", "yes", "never"), n, TRUE), levels = c("no", "yes", "never"))
    d$fz[d$fz == "never"] <- "no"
    DBI::dbWriteTable(con, "d2", d)
    myf <- function(v) v * 3
    fr <- xtx_frame_remote(y ~ x + f, con, table = "d2", weights = 2 * w, subset = x > 0)
    expect_inherits(fr, "xtx_remote_frame")
    expect_inherits(fr$x, "xtx_remote")
    expect_identical(dim(fr$x), c(as.numeric(sum(keep)), ncol(D)))
    expect_true(same(sum(fr$weights), 2 * sum(d$w[keep])))
    expect_identical(fr$response$kind, "numeric")
    expect_identical(fr$response$ncol, 1L)
    expect_true(same(sum(fr$response$y), sum(d$y[keep])))
    expect_null(fr$offset)
    expect_identical(unname(fr$types[c("y", "b", "lg", "dt")]), c("double", "character", "logical", "other"))
    expect_identical(fr$na.action, "omit")
    expect_identical(fr$xlevels, list(f = levels(droplevels(d$f[keep]))))
    expect_identical(attr(fr$terms, "term.labels"), c("x", "f"))
    expect_true(any(grepl("remote model frame", capture.output(print(fr)))))
    ## the same model by the columns of the frame, against lm()
    sw <- sqrt(fr$weights)
    b <- solve(crossprod(sw * fr$x), crossprod(sw * fr$x, sw * fr$response$y))
    expect_true(same(b, coef(lm(y ~ x + f, d, weights = 2 * w, subset = x > 0)), 1e-8))
    ## `data` by name, in any position; no `data`, and data in memory: a model frame
    fr1 <- xtx_frame_remote(table = "d2", data = con, formula = y ~ x)
    expect_inherits(fr1, "xtx_remote_frame")
    expect_identical(design_frame(y ~ x, d), model.frame(y ~ x, d))
    expect_identical(design_frame(data = d, y ~ x, weights = w), model.frame(data = d, y ~ x, weights = w))
    yy <- d$y
    xx <- d$x
    expect_identical(design_frame(yy ~ xx), model.frame(yy ~ xx))
    ## an argument evaluated in R, an offset() term and an `offset`: one sum
    expect_message(
        fr2 <- xtx_frame_remote(y ~ x + offset(w), con, table = "d2", weights = myf(w), offset = x),
        "Evaluated in R: weights `myf(w)`",
        fixed = TRUE
    )
    expect_true(same(sum(fr2$weights), 3 * sum(d$w)))
    expect_true(same(sum(fr2$offset), sum(d$w + d$x)))
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", weights = myf(w), engine = "sql"), "SQL engine cannot")
    ## weights and offset evaluated in R that give matrices: their numbers of columns
    fr3 <- suppressMessages(xtx_frame_remote(y ~ x, con, table = "d2", weights = cbind(w, w), offset = cbind(x, x, x)))
    expect_identical(fr3$ncol, c(weights = 2L, offset = 3L))
    expect_identical(fr$ncol, c(weights = 1L, offset = 1L))
    ## extra columns that must be present (bare names); unknown arguments
    fr4 <- xtx_frame_remote(y ~ x, con, table = "d2", a, b)
    expect_identical(dim(fr4$x)[1L], as.numeric(sum(!is.na(d$a))))
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", nosuch), "No column `nosuch` in the remote data.", fixed = TRUE)
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", foo = 1), "Unknown arguments: foo", fixed = TRUE)
    expect_error(xtx_frame_remote(y ~ x, con), "needs `table`", fixed = TRUE)
    ## na.action
    expect_identical(xtx_frame_remote(y ~ x + a, con, table = "d2", na.action = na.exclude)$na.action, "exclude")
    expect_error(xtx_frame_remote(y ~ x + a, con, table = "d2", na.action = "na.fail"), "missing values in object")
    expect_error(xtx_frame_remote(y ~ x + a, con, table = "d2", na.action = na.pass), "NA/NaN/Inf in 'x'")
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", na.action = function(x) x), "`na.action` must be")
    ## columns of the wrong type as weights and offset: the errors of lm()
    expect_error(
        xtx_frame_remote(y ~ x, con, table = "d2", weights = b),
        "'weights' must be a numeric vector",
        fixed = TRUE
    )
    expect_error(
        xtx_frame_remote(y ~ x, con, table = "d2", weights = lg),
        "'weights' must be a numeric vector",
        fixed = TRUE
    )
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", offset = dt), "'offset' must be numeric", fixed = TRUE)
    expect_error(
        xtx_frame_remote(y ~ x + offset(b), con, table = "d2"),
        "non-numeric argument to binary operator",
        fixed = TRUE
    )
    expect_error(xtx_frame_remote(y ~ x, con, table = "d2", subset = x > 100), "0 (non-NA) cases", fixed = TRUE)
    ## the response, of any type
    r0 <- xtx_frame_remote(~x, con, table = "d2")$response
    expect_identical(r0$kind, "none")
    rl <- xtx_frame_remote(lg ~ f, con, table = "d2")$response
    expect_identical(rl$kind, "logical")
    expect_equal(sum(rl$y), sum(d$lg))
    rf <- xtx_frame_remote(fz ~ x, con, table = "d2", subset = x > 0)$response
    expect_identical(rf$kind, "factor")
    expect_identical(rf$levels, c("no", "yes"))
    expect_equal(sum(col_ifelse(rf$y == "yes", 1, 0)), sum(d$fz[keep] == "yes"))
    expect_equal(sum(col_ifelse(rf$y != "yes", 1, 0)), sum(d$fz[keep] != "yes"))
    expect_error(rf$y == c("a", "b"), "one string")
    rc <- xtx_frame_remote(b ~ x, con, table = "d2")$response
    expect_identical(rc$kind, "factor")
    expect_identical(rc$levels, sort(unique(d$b)))
    ro <- xtx_frame_remote(dt ~ x, con, table = "d2")$response
    expect_identical(ro[c("kind", "ncol")], list(kind = "other", ncol = 1L))
    expect_null(ro$y)
    rm2 <- xtx_frame_remote(cbind(s1, s2) ~ x, con, table = "d2")$response
    expect_identical(rm2[c("kind", "ncol")], list(kind = "matrix", ncol = 2L))
    expect_equal(sum(rm2$cols[[1L]] + rm2$cols[[2L]]), 5 * n)
    rm3 <- xtx_frame_remote(cbind(s1, s2, a) ~ x, con, table = "d2")
    expect_identical(rm3$response$ncol, 3L)
    expect_identical(length(rm3$response$cols), 2L)
    expect_identical(dim(rm3$x)[1L], as.numeric(sum(!is.na(d$a))))
    ## cbind() of one column is that column
    expect_identical(xtx_frame_remote(cbind(lg) ~ x, con, table = "d2")$response$kind, "logical")
    expect_identical(xtx_frame_remote(cbind(y) ~ x, con, table = "d2")$response$kind, "numeric")
    ## (but of a factor column: a matrix of one column, its codes, as in memory)
    rz <- suppressMessages(xtx_frame_remote(cbind(fz) ~ x, con, table = "d2"))$response
    expect_identical(rz[c("kind", "ncol")], list(kind = "matrix", ncol = 1L))
    expect_equal(sum(rz$cols[[1L]]), sum(as.integer(d$fz)))
    expect_identical(xtx_frame_remote(cbind() ~ x, con, table = "d2")$response$cols, list())
    ## a response evaluated in R that gives a matrix: its number of columns
    rk <- suppressMessages(xtx_frame_remote(as.matrix(data.frame(y, x)) ~ f, con, table = "d2"))$response
    expect_identical(rk[c("kind", "ncol")], list(kind = "numeric", ncol = 2L))
    ## Parquet paths as data
    pq <- tempfile(fileext = ".parquet")
    DBI::dbExecute(con, sprintf("COPY d2 TO '%s' (FORMAT PARQUET)", pq))
    fp <- xtx_frame_remote(y ~ x + f, pq, weights = w)
    expect_inherits(fp, "xtx_remote_frame")
    expect_true(same(sum(fp$weights), sum(d$w)))
    unlink(pq)

    test_con_done(con)
}

## ---- review regressions: design_frame() matches arguments as model.frame() ----
dm <- data.frame(y = c(1, 2, 3, 4, 5, 6), x = c(-1, 1, -2, 2, -3, 3), w = 1:6)
## partially matched names: `dat =`, `f =` (the argument after them is the subset)
expect_identical(design_frame(y ~ x, dat = dm, x > 0), model.frame(y ~ x, dat = dm, x > 0))
expect_identical(design_frame(f = y ~ x, dm, x > 0), model.frame(f = y ~ x, dm, x > 0))
expect_identical(design_frame(y ~ x, dat = dm, weights = w), model.frame(y ~ x, dat = dm, weights = w))
## an object with a model.frame() method that never evaluates its second
## argument: nothing is forced
model.frame.xtx_test_cls <- function(formula, ...) "method"
obj <- structure(list(), class = "xtx_test_cls")
expect_identical(design_frame(obj, undefined_symbol_xtx), "method")
## col_ifelse(missing =) in memory with a numeric test
expect_identical(col_ifelse(c(1, -1, NA, NaN, 0), 1, 0, missing = 0), c(1, 1, 0, 0, 0))
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "dm", cbind(id = 1:5, data.frame(v = c(1, -1, NA, NaN, 0), u = 1:5)))
    Rm <- design_matrix(~u, con, table = "dm", na.action = na.pass)
    rows <- function(col) {
        o <- as.data.frame(col, keep = "id")
        o[[2L]][order(o$id)]
    }
    v <- design_column(Rm, DBI::SQL("s.v"))
    ## a numeric remote test: NaN is missing, as in memory
    expect_equal(rows(col_ifelse(v, 1, 0, missing = 0)), c(1, 1, 0, 0, 0))
    expect_equal(rows(col_ifelse(v, 1, 0, missing = 7)), c(1, 1, 7, 7, 0))
    ## a test in R with remote yes/no: `missing` where it is NA
    u <- design_column(Rm, "u")
    expect_equal(rows(col_ifelse(NA, u, 0, missing = 5)), rep(5, 5))
    expect_equal(rows(col_ifelse(TRUE, u, 0, missing = 5)), as.numeric(1:5))
    ## remotely: partial `dat =`; a misspelt argument is an error
    DBI::dbWriteTable(con, "dmm", dm)
    expect_inherits(xtx_frame_remote(y ~ x, dat = con, table = "dmm"), "xtx_remote_frame")
    expect_error(xtx_frame_remote(y ~ x, con, table = "dmm", weight = w), "Unknown arguments: weight", fixed = TRUE)
    expect_inherits(xtx_frame_remote(y ~ x, con, w, table = "dmm"), "xtx_remote_frame")
    test_con_done(con)
}

## col_math(, "lgamma_positive"): lgamma() of positive values, in memory and remotely
expect_identical(col_math(c(1, 2.5, 10), "lgamma_positive"), lgamma(c(1, 2.5, 10)))
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "dl", data.frame(u = c(1, 2.5, 10, 100)))
    Rl <- design_matrix(~u, con, table = "dl")
    expect_equal(sum(col_math(design_column(Rl, "u"), "lgamma_positive")), sum(lgamma(c(1, 2.5, 10, 100))))
    test_con_done(con)
}

if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    ## yty NaN by arithmetic (Inf - Inf)
    DBI::dbWriteTable(con, "dnan", data.frame(y = c(1e200, 1e200), v = c(2, -1)))
    Rn <- design_matrix(~1, con, table = "dnan")
    mn <- moments(Rn, design_column(Rn, "y"), design_column(Rn, "v"))
    expect_true(is.nan(mn$yty))
    ## an exact zero factor: a zero term, not (w x) y = Inf * 0
    DBI::dbWriteTable(con, "dzero", data.frame(y = c(0, 1), x = c(1e200, 1), w = c(1e200, 1)))
    Rz0 <- design_matrix(y ~ x, con, table = "dzero")
    mz <- moments(Rz0, design_column(Rz0, "y"), design_column(Rz0, "w"))
    expect_identical(as.vector(mz$xty), c(1, 1))
    test_con_done(con)
}
