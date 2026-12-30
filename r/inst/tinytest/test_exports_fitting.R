## The exported functions that fitting code is written with (xtx.fit uses
## no internal function of XtX): col_math(), col_pmin() and col_pmax(checked
## = FALSE), augmented_gram(), qr(D, y =), pivoted_chol(), design_subset()
## (with keep = NULL: the alignment), design_key(), is.na() of a key,
## key_codes(), design_statistic() and the group functions on bare codes,
## the unexported design_group_sums() (bare codes and groupings), and the
## remote frame with
## design_resolve(response =). In memory and on DuckDB, against base R.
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

## ---- augmented_gram() ----
m <- XtX:::xtx_augmented_gram(D, d$y, d$w)
X <- as.matrix(D)
m0 <- XtX:::xtx_augmented_gram(D, d$y)
expect_true(same(m0$tss, sum((d$y - mean(d$y))^2)))
## X'WX and X'Wz from one cross-product of [X z] (xtx_gram_xty()): X'WX is
## that of crossprod() to rounding (the same moments, but the BLAS product
## of the dense columns has one more column, and OpenBLAS may then block
## and sum it in another order), X'Wz that of crossprod(D, w z) to rounding; on numeric, factor (treatment and sum contrasts) and mixed
## designs, with and without weights and an intercept, and with z outside
## the bounds of the structured kernels (the two products then).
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
            mz <- XtX:::xtx_augmented_gram(Dz, dz$y, wz)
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
    list(c(50000L, 2L, 1L), c(50000L, 1L, 1L)),
    list(c(TRUE, FALSE, TRUE), 1:3)
)) {
    expect_silent(XtX:::xtx_augmented_gram(D3, a[[1]], a[[2]]))
    expect_identical(suppressWarnings(XtX:::xtx_augmented_gram(D3, a[[1]], a[[2]])), XtX:::xtx_augmented_gram(D3, dbl(a[[1]]), dbl(a[[2]])))
}
expect_identical(XtX:::xtx_augmented_gram(D3, d3$y)$yty, sum(as.double(d3$y)^2))
## the centered sum of squares: rows of zero weight and finite response
## add nothing (their squared deviation may overflow), a row of tiny weight
## its (representable) weighted square, also where the square underflows;
## the same in the C kernel and in the R code of other vectors (named)
D1 <- design_matrix(~1, data.frame(a = 1:3))
rel <- function(a, e) isTRUE(abs(a / e - 1) < 1e-14)
for (nm in c(FALSE, TRUE)) {
    v <- function(x) if (nm) setNames(x, letters[seq_along(x)]) else x
    m1 <- XtX:::xtx_augmented_gram(D1, v(c(1, 3, 1e200)), c(1, 1, 0))
    expect_identical(c(m1$yty, m1$tss), c(10, 2))
    expect_identical(m1, XtX:::xtx_augmented_gram(D1[1:2, ], v(c(1, 3)), c(1, 1)))
    expect_true(rel(XtX:::xtx_augmented_gram(D1, v(c(1, 3, 1e200)), c(1, 1, 1e-300))$tss, 1e100))
    expect_true(rel(XtX:::xtx_augmented_gram(D1[1:2, ], v(c(-1e-200, 1e-200)), c(1e300, 1e300))$tss, 2e-100))
    ## a deviation z - zbar that overflows: 0 at zero weight, and with a
    ## tiny weight 4 (w h) h, h = z/2 - zbar/2
    expect_identical(XtX:::xtx_augmented_gram(D1[1:2, ], v(c(1e308, -1e308)), c(1, 0))$tss, 0)
    expect_true(rel(XtX:::xtx_augmented_gram(D1[1:2, ], v(c(1e308, -1e308)), c(1, 2^-1070))$tss, 4 * ((2^-1070 * 1e308) * 1e308)))
    ## missing or non-finite responses, and a zero total weight, stay NaN or NA
    expect_true(is.na(XtX:::xtx_augmented_gram(D1, v(c(1, 3, Inf)), c(1, 1, 0))$tss))
    expect_true(is.na(XtX:::xtx_augmented_gram(D1, v(c(1, 3, NA)), c(1, 1, 0))$tss))
    expect_true(is.na(XtX:::xtx_augmented_gram(D1, v(c(1, 3, 5)), c(0, 0, 0))$tss))
}
yb <- dz$y
yb[1] <- 1e-60
mb <- XtX:::xtx_augmented_gram(Dz, yb, dz$w)
expect_identical(mb$xty, crossprod(Dz, dz$w * yb))

## ---- pivoted_chol() ----
Z <- cbind(1, x = 1:6, x2 = 2 * (1:6), z = c(1, 0, 2, 1, 3, 0))
G <- crossprod(Z)
ch <- pivoted_chol(G, diag(G), 1e-14)
expect_identical(ch$rank, 3L)
expect_identical(ch$pivot, c(1L, 2L, 4L, 3L))
expect_true(same(crossprod(ch$R[1:3, 1:3]), G[c(1, 2, 4), c(1, 2, 4)]))

## ---- design_subset() ----
keep <- d$x > 0
s <- design_subset(D, keep, list(y = d$y, more = list(w = d$w, none = NULL), key = d["a"]))
expect_identical(dim(s$x), c(sum(keep), ncol(D)))
expect_identical(s$cols$y, d$y[keep])
expect_identical(s$cols$more$w, d$w[keep])
expect_null(s$cols$more$none)
expect_identical(s$cols$key, d[keep, "a", drop = FALSE])
## missing values of `keep` count as FALSE
kn <- keep
kn[1:3] <- NA
expect_identical(nrow(design_subset(D, kn)$x), sum(keep[-(1:3)]))
## keep = NULL: no row is dropped, the design and the columns are aligned
al <- design_subset(D, cols = list(y = d$y))
expect_identical(al$cols$y, d$y)
expect_identical(dim(al$x), dim(D))
expect_identical(design_subset(D, NULL, list(y = d$y))$cols$y, d$y)

## ---- keys and bare codes ----
k <- design_key(D, "a", d)
expect_true(is.data.frame(k))
ok <- stats::complete.cases(k)
expect_identical(ok, !is.na(d$a))
expect_error(design_key(D, "nosuch", d), "No variable")
## (a key of several variables: the data frame as.data.frame() makes of them)
kk <- design_key(D, c("b", "a", "f"), d)
kref <- as.data.frame(list(d$b, d$a, d$f), stringsAsFactors = FALSE)
names(kref) <- c("b", "a", "f")
expect_true(identical(kk, kref, attrib.as.set = FALSE))
s <- design_subset(D, ok, list(k = k, y = d$y, w = d$w, b = d["b"]))
cd <- key_codes(s$cols$k)
ref <- sort(unique(d$a))
expect_identical(cd$levels$a, ref)
expect_identical(cd$codes$G, length(ref))
expect_identical(cd$codes$codes, match(d$a[ok], ref))
expect_equal(cd$n, as.vector(table(d$a[ok])))
g <- cd$codes
expect_inherits(g, "xtx_codes")
## the group functions on bare codes, against rowsum() and table()
expect_true(same(design_statistic(s$cols$y, "sum", by = g), rowsum(d$y[ok], d$a[ok])))
gb <- key_codes(s$cols$b)$codes
ct <- group_crosstab(g, gb)
expect_true(same(as.matrix(ct), table(d$a[ok], d$b[ok])))
expect_true(same(as.matrix(group_crosstab(g, gb, s$cols$w)), xtabs(w ~ a + b, d[ok, ])))
expect_identical(group_lookup(seq_len(g$G) * 10, g), match(d$a[ok], ref) * 10)
expect_false(group_nested(g, gb))
expect_true(group_nested(g, g))
## several groupings in one call
gs <- design_statistic(s$cols$y, "sum", by = list(g, gb))
expect_true(same(gs[[1L]], rowsum(d$y[ok], d$a[ok])))
expect_true(same(gs[[2L]], rowsum(d$y[ok], d$b[ok])))
## grouped sums of the design, for several groupings
Xs <- as.matrix(s$x)
dg <- XtX:::design_group_sums(s$x, list(g, gb), w = s$cols$w, extra = s$cols$y)
expect_true(same(dg[[1L]]$S, rowsum(s$cols$w * Xs, d$a[ok])))
expect_true(same(dg[[2L]]$n, rowsum(s$cols$w, d$b[ok])))
expect_true(same(dg[[1L]]$extra, rowsum(s$cols$w * s$cols$y, d$a[ok])))
fs <- XtX:::design_group_sums(s$x, list(g, gb), w = s$cols$w, extra = s$cols$y, pairs = list(c(1L, 2L)))
expect_true(same(fs$gs[[1L]]$S, dg[[1L]]$S))
expect_true(same(fs$gs[[2L]]$n, dg[[2L]]$n))
expect_identical(length(fs$ct), 1L)
## groupings of design_groups(), alone or with bare codes
sD <- design_matrix(y ~ x + f, d[ok, ])
gg <- design_groups(sD, d[ok, "b", drop = FALSE])
dq <- XtX:::design_group_sums(sD, list(g, gg), w = s$cols$w, extra = s$cols$y)
expect_true(same(dq[[1L]]$S, dg[[1L]]$S))
expect_true(same(dq[[2L]]$S, dg[[2L]]$S))
expect_true(same(dq[[2L]]$extra, dg[[2L]]$extra))
expect_error(XtX:::design_group_sums(sD, list(1)), "design_groups")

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
    ## augmented_gram()
    mr <- XtX:::xtx_augmented_gram(R, yr, wr)
    expect_true(same(mr$tss, m$tss, 1e-8))
    ## the centered sum of squares in SQL, as in memory: zero weights and
    ## tiny weights on a large deviation, and a zero total weight that stays
    ## missing; on a scaled design (the moments of remote columns)
    DBI::dbWriteTable(
        con,
        "dz",
        data.frame(y = c(1, 3, 1e200, 5), w = c(1, 1, 0, 0), t = c(1, 1, 1e-300, 0), z = 1, s = 1)
    )
    Rz <- design_matrix(y ~ 1, con, table = "dz")
    DBI::dbWriteTable(con, "dz2", data.frame(y = c(1e308, -1e308), w = c(1, 0), t = c(1, 2^-1070), s = 1))
    Rz2 <- design_matrix(y ~ 1, con, table = "dz2")
    for (Ri in list(Rz2, Rz2 * design_column(Rz2, "s"))) {
        expect_identical(XtX:::xtx_augmented_gram(Ri, design_column(Rz2, "y"), design_column(Rz2, "w"))$tss, 0)
        expect_true(rel(
            XtX:::xtx_augmented_gram(Ri, design_column(Rz2, "y"), design_column(Rz2, "t"))$tss,
            4 * ((2^-1070 * 1e308) * 1e308)
        ))
    }
    for (Ri in list(Rz, Rz * design_column(Rz, "s"))) {
        expect_identical(XtX:::xtx_augmented_gram(Ri, design_column(Rz, "y"), design_column(Rz, "w"))$tss, 2)
        expect_true(rel(XtX:::xtx_augmented_gram(Ri, design_column(Rz, "y"), design_column(Rz, "t"))$tss, 1e100))
        expect_true(is.na(XtX:::xtx_augmented_gram(Ri, design_column(Rz, "y"), 0 * design_column(Rz, "z"))$tss))
    }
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
            mr <- XtX:::xtx_augmented_gram(Rh, design_column(Rh, "y"), design_column(Rh, wn))
            mm <- XtX:::xtx_augmented_gram(Mh, dh$y, dh[[wn]])
            for (k in c("xtx", "xty", "yty", "tss")) {
                expect_true(same(mr[[k]], mm[[k]], 1e-14), info = paste(wn, k))
            }
        }
        for (wn in c("n", "nan")) {
            mr <- XtX:::xtx_augmented_gram(Rh, design_column(Rh, "y"), design_column(Rh, wn))
            expect_true(is.na(mr$yty) && all(is.na(mr$xty)) && is.na(mr$tss), info = wn)
        }
    }
    expect_identical(as.vector(XtX:::xtx_augmented_gram(Rh, design_column(Rh, "y"), design_column(Rh, "w"))$yty), 10)
    Ru <- design_matrix(y ~ 1, con, table = "dh")
    mu <- XtX:::xtx_augmented_gram(Ru, design_column(Ru, "u"))
    expect_true(is.nan(mu$xty[1L]) && mu$yty == Inf)
    ## an extreme product in range with its weight: x z = 2^-1040 (subnormal,
    ## exact) times w = 2^1020 is 2^-20, as in memory (not w x first: Inf)
    de <- data.frame(z = 2^-1060, x = 2^20, w = 2^1020)
    DBI::dbWriteTable(con, "de", de)
    Re <- design_matrix(z ~ 0 + x, con, table = "de")
    me <- XtX:::xtx_augmented_gram(Re, design_column(Re, "z"), design_column(Re, "w"))
    expect_identical(as.vector(me$xty), 2^-20)
    expect_identical(as.vector(me$xty), as.vector(XtX:::xtx_augmented_gram(design_matrix(z ~ 0 + x, de), de$z, de$w)$xty))
    ## an infinite weight on a product that underflows (x x = 0): weight
    ## first, (w x) x = Inf, as in memory (not 0 * Inf)
    dn <- data.frame(x = 1e-200, w = Inf, y = 1e-200)
    DBI::dbWriteTable(con, "dn", dn)
    Rn <- design_matrix(y ~ 0 + x, con, table = "dn")
    mn <- XtX:::xtx_augmented_gram(Rn, design_column(Rn, "y"), design_column(Rn, "w"))
    mm <- XtX:::xtx_augmented_gram(design_matrix(y ~ 0 + x, dn), dn$y, dn$w)
    for (k in c("xtx", "xty", "yty")) {
        expect_identical(as.vector(mn[[k]]), as.vector(mm[[k]]), info = k)
    }
    expect_identical(as.vector(mn$xtx), Inf)
    ## a design column that rounded to 0 stays 0: a = b = 2^-600, a:b = 0 in
    ## memory, so X'Wy is 0 with y = 2^800, w = 2^-100 (not a b y w = 2^-500)
    dz0 <- data.frame(a = 2^-600, b = 2^-600, y = 2^800, w = 2^-100)
    DBI::dbWriteTable(con, "dz0", dz0)
    Rz0 <- design_matrix(y ~ 0 + a:b, con, table = "dz0")
    mz0 <- XtX:::xtx_augmented_gram(Rz0, design_column(Rz0, "y"), design_column(Rz0, "w"))
    mm <- XtX:::xtx_augmented_gram(design_matrix(y ~ 0 + a:b, dz0), dz0$y, dz0$w)
    expect_identical(c(as.vector(mz0$xtx), as.vector(mz0$xty)), c(0, 0))
    expect_identical(c(as.vector(mm$xtx), as.vector(mm$xty)), c(0, 0))
    ## a zero weight on an interaction column that overflows (x u = Inf): NaN,
    ## as in memory, not 0 (the factors are finite)
    di <- data.frame(x = 1e200, u = 1e200, w = 0, y = 1)
    DBI::dbWriteTable(con, "di", di)
    Ri <- design_matrix(y ~ 0 + x:u, con, table = "di")
    mi <- XtX:::xtx_augmented_gram(Ri, design_column(Ri, "y"), design_column(Ri, "w"))
    mm <- XtX:::xtx_augmented_gram(design_matrix(y ~ 0 + x:u, di), di$y, di$w)
    expect_true(is.nan(mi$xtx[1L]) && is.nan(mi$xty[1L]) && is.nan(mm$xtx[1L]) && is.nan(mm$xty[1L]))
    mi <- XtX:::xtx_augmented_gram(Ri, design_column(Ri, "y"), design_column(Ri, "w") + 1)
    expect_identical(c(mi$xtx[1L], mi$xty[1L]), c(Inf, Inf))
    ## a table emptied after the design: the sums of no rows are 0
    DBI::dbWriteTable(con, "d0", data.frame(y = c(1, 2), x = c(2, 3), w = c(1, 2)))
    R0 <- design_matrix(y ~ x, con, table = "d0")
    DBI::dbExecute(con, "DELETE FROM d0")
    m0 <- XtX:::xtx_augmented_gram(R0, design_column(R0, "y"), design_column(R0, "w"))
    expect_true(all(c(m0$xtx, m0$xty, m0$yty, m0$n, m0$sumw) == 0))
    ## qr(D, y =): X'y from the same scan, the same coefficients
    q <- qr(R, y = yr)
    expect_true(same(qr.coef(q, yr), coef(lm(y ~ x + f, d)), 1e-8))
    expect_true(same(qr.coef(qr(R), yr), coef(lm(y ~ x + f, d)), 1e-8))
    ## (the message names what a user can write, and it works: xtx#yxcr)
    expect_error(qr(R, y = "y"), "column of the design, such as `with(x, y)`", fixed = TRUE)
    expect_true(same(qr.coef(qr(R, y = with(R, y)), yr), coef(lm(y ~ x + f, d)), 1e-8))
    ## design_subset(): the rows, and the columns over them
    sr <- design_subset(R, xr > 0, list(y = yr, none = NULL))
    expect_identical(dim(sr$x)[1L], as.numeric(sum(keep)))
    expect_true(same(sum(sr$cols$y), sum(d$y[keep])))
    expect_null(sr$cols$none)
    ## keys with missing values, bare codes on the stored values; is.na() of
    ## a key takes columns of any type, variable by variable
    kr <- design_key(R, "a")
    okr <- !is.na(kr)
    expect_equal(sum(okr), sum(ok))
    kb <- design_key(R, c("b", "a", "x"))
    nab <- is.na(kb)
    expect_identical(dim(nab)[2L], 3)
    expect_equal(sum(nab[, 1L]), 0)
    expect_equal(sum(nab[, 2L]), sum(is.na(d$a)))
    expect_equal(sum(nab[, 3L]), 0)
    s2 <- design_subset(R, okr, list(k = kr, y = yr, w = wr, b = design_key(R, "b")))
    cdr <- key_codes(s2$cols$k)
    expect_identical(as.integer(cdr$levels[[1L]]), ref)
    expect_equal(as.numeric(cdr$n), as.vector(table(d$a[ok])))
    gr <- cdr$codes
    expect_true(same(design_statistic(s2$cols$y, "sum", by = gr), rowsum(d$y[ok], d$a[ok])))
    gbr <- key_codes(s2$cols$b)$codes
    expect_true(same(as.matrix(group_crosstab(gr, gbr)), table(d$a[ok], d$b[ok])))
    gsr <- design_statistic(s2$cols$y, "sum", by = list(gr, gbr))
    expect_true(same(gsr[[2L]], rowsum(d$y[ok], d$b[ok])))
    dgr <- XtX:::design_group_sums(s2$x, list(gr, gbr), w = s2$cols$w)
    expect_true(same(dgr[[1L]]$S, dg[[1L]]$S, 1e-8))
    ## (a grouping of design_groups() with bare codes)
    ggr <- design_groups(R, "b")
    dgg <- XtX:::design_group_sums(R, list(ggr), w = wr)
    expect_true(same(dgg[[1L]]$n, rowsum(d$w, d$b)))
    lk <- group_lookup(seq_len(gr$G) * 10, gr)
    expect_true(same(sum(lk), sum(match(d$a[ok], ref) * 10)))
    ## keep = NULL remotely: the columns on the design returned
    alr <- design_subset(R, cols = list(y = yr, none = NULL))
    expect_true(same(sum(alr$cols$y), sum(d$y)))
    expect_null(alr$cols$none)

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

    ## ---- design_resolve(response =): the response on an existing design ----
    R2 <- design_matrix(~x, con, table = "d2")
    rr <- design_resolve(R2, list(weights = quote(w)), environment(), response = quote(cbind(s1, s2)))
    expect_identical(rr$response$kind, "matrix")
    expect_equal(sum(rr$response$cols[[2L]]), sum(d$s2))
    expect_true(same(sum(rr$cols$weights), sum(d$w)))
    expect_identical(names(rr$cols), "weights")
    rr <- design_resolve(R2, list(), environment(), response = quote(fz))
    expect_identical(rr$response$levels, c("no", "yes"))
    expect_error(design_resolve(D, list(), response = quote(y)), "remote design")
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

## the centered sum of squares of a remote response whose mean is not
## finite (an infinite response) is NaN, as in memory, not 0 (Roborev 1315)
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "dinf", data.frame(y = c(1, Inf, 2), w = c(1, 1, 1)))
    Ri <- design_matrix(~1, con, table = "dinf")
    Mi <- design_matrix(~1, data.frame(y = c(1, Inf, 2)))
    expect_true(is.nan(XtX:::xtx_augmented_gram(Ri, design_column(Ri, "y"))$tss))
    expect_true(is.nan(XtX:::xtx_augmented_gram(Ri, design_column(Ri, "y"), weights = design_column(Ri, "w"))$tss))
    expect_true(is.nan(XtX:::xtx_augmented_gram(Mi, c(1, Inf, 2))$tss))
    ## finite responses whose sum overflows: an infinite mean, tss Inf as in
    ## memory (the deviations are infinite), weighted or not
    DBI::dbWriteTable(con, "dbig", data.frame(y = c(1e308, 1e308), w = c(1, 1)))
    Rb <- design_matrix(~1, con, table = "dbig")
    Mb <- design_matrix(~1, data.frame(y = c(1e308, 1e308)))
    expect_identical(XtX:::xtx_augmented_gram(Mb, c(1e308, 1e308))$tss, Inf)
    expect_identical(XtX:::xtx_augmented_gram(Rb, design_column(Rb, "y"))$tss, Inf)
    expect_identical(
        XtX:::xtx_augmented_gram(Rb, design_column(Rb, "y"), weights = design_column(Rb, "w"))$tss,
        XtX:::xtx_augmented_gram(Mb, c(1e308, 1e308), weights = c(1, 1))$tss
    )
    ## yty NaN by arithmetic (Inf - Inf), the mean and tss finite
    DBI::dbWriteTable(con, "dnan", data.frame(y = c(1e200, 1e200), v = c(2, -1)))
    Rn <- design_matrix(~1, con, table = "dnan")
    mn <- XtX:::xtx_augmented_gram(Rn, design_column(Rn, "y"), weights = design_column(Rn, "v"))
    expect_true(is.nan(mn$yty))
    expect_identical(
        mn$tss,
        XtX:::xtx_augmented_gram(design_matrix(~1, data.frame(y = 1:2)), c(1e200, 1e200), weights = c(2, -1))$tss
    )
    ## an exact zero factor: a zero term, not (w x) y = Inf * 0
    DBI::dbWriteTable(con, "dzero", data.frame(y = c(0, 1), x = c(1e200, 1), w = c(1e200, 1)))
    Rz0 <- design_matrix(y ~ x, con, table = "dzero")
    mz <- XtX:::xtx_augmented_gram(Rz0, design_column(Rz0, "y"), weights = design_column(Rz0, "w"))
    expect_identical(as.vector(mz$xty), c(1, 1))
    test_con_done(con)
}
