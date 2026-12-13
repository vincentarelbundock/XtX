if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# design_replace(): the design of a model at other values of some of its
# variables, from the values of the variables of its model frame.
set.seed(91)
n <- 60L
d <- data.frame(
    y = rnorm(n),
    a = runif(n),
    z = rnorm(n),
    m = rep(0:1, 30),
    f = gl(3, 20),
    g = factor(sample(c("u", "v"), n, TRUE))
)
fit <- lm(y ~ splines::ns(a, 3) * (f + z) + m * g, data = d)
D <- design_matrix(fit, newdata = d)
b <- coef(fit)
b[is.na(b)] <- 0
pv <- attr(terms(fit), "predvars")
ref_at <- function(nd) unname(stats::model.matrix(fit, data = nd))

# a spline basis at a single value, recycled to every row: the design of the
# data with that value, as model.matrix() builds it with the model's knots
for (a0 in c(0.1, 0.5, 0.93)) {
    basis <- eval(pv[[3L]], list(a = a0))
    Dr <- design_replace(D, list("splines::ns(a, 3)" = basis))
    nd <- transform(d, a = a0)
    expect_equal(unname(as.matrix(Dr)), ref_at(nd), tolerance = 1e-14, info = paste("a =", a0))
    expect_equal(drop(Dr %*% b), drop(ref_at(nd) %*% b), tolerance = 1e-12)
    expect_equal(unname(design_statistic(Dr, "sum", by = d$f)), unname(rowsum(ref_at(nd), d$f)), tolerance = 1e-12)
}
# one value per row, an integer variable given doubles, and a factor
a1 <- runif(n)
Dr <- design_replace(
    D,
    list("splines::ns(a, 3)" = eval(pv[[3L]], list(a = a1)), m = 1, g = factor("v", levels = c("u", "v")))
)
nd <- transform(d, a = a1, m = 1L, g = factor("v", levels = c("u", "v")))
expect_equal(unname(as.matrix(Dr)), ref_at(nd), tolerance = 1e-14)
# the original design is unchanged, and the set-up and its cache are shared
expect_equal(unname(as.matrix(D)), unname(stats::model.matrix(fit)), tolerance = 0)
expect_identical(attr(Dr$setup, "xtx_shared"), attr(D$setup, "xtx_shared"))
expect_identical(dim(Dr), dim(D))
expect_identical(dimnames(Dr)[[2L]], dimnames(D)[[2L]])
# no values: the design itself
expect_identical(design_replace(D), D)
# errors: unknown variables, wrong shapes or levels, unnamed values
expect_error(design_replace(D, list(a = 1)), "Not a variable")
expect_error(design_replace(D, list("splines::ns(a, 3)" = c(1, 2))), "3 columns")
expect_error(design_replace(D, list("splines::ns(a, 3)" = matrix(0, 2, 3))), "rows or one")
expect_error(design_replace(D, list(f = factor("a", levels = c("a", "b")))), "levels")
expect_error(design_replace(D, list(z = "x")), "numeric")
expect_error(design_replace(D, list(1)), "named")
expect_error(design_replace(D, 1), "must be a list")
# a variable named like the argument of the function
dx <- data.frame(y = rnorm(20), x = runif(20))
Dx <- design_matrix(lm(y ~ x, dx), newdata = dx)
expect_equal(drop(design_replace(Dx, list(x = 0.5)) %*% c(1, 2)), rep(2, 20), tolerance = 0)
expect_error(design_replace(as.matrix(D), list(z = 1)), "design in memory")

# Variables given one value for every row are folded: products and grouped
# sums use the reduced design (the variables set to 1) and agree with those of
# the dense design; as.matrix() is unchanged (the dense design itself).
set.seed(92)
n <- 300L
d3 <- data.frame(
    y = rnorm(n),
    a = runif(n),
    z = rnorm(n),
    u = rnorm(n),
    f = gl(3, 100),
    g = factor(sample(letters[1:4], n, TRUE)),
    m = rep(0:1, 150)
)
fit3 <- lm(y ~ splines::ns(a, 4) * m * (z + f) + u:g + poly(z, 2):a, data = d3)
D3 <- design_matrix(fit3, newdata = d3)
pv3 <- attr(terms(fit3), "predvars")
b3 <- rnorm(ncol(D3))
B3 <- matrix(rnorm(ncol(D3) * 3), ncol = 3)
for (a0 in c(0.05, 0.5, 0.97)) {
    vals <- list("splines::ns(a, 4)" = eval(pv3[[3L]], list(a = a0)), a = a0)
    Dr <- design_replace(D3, vals)
    expect_false(is.null(XtX:::xtx_fold_of(Dr)), info = paste("folded at", a0))
    expect_true(ncol(XtX:::xtx_fold_of(Dr)$red) < ncol(Dr))
    X <- stats::model.matrix(fit3, data = transform(d3, a = a0))
    expect_equal(unname(as.matrix(Dr)), unname(X), tolerance = 0)
    expect_equal(unname(drop(Dr %*% b3)), unname(drop(X %*% b3)), tolerance = 1e-12)
    expect_equal(unname(Dr %*% B3), unname(X %*% B3), tolerance = 1e-12)
    w3 <- runif(n)
    expect_equal(unname(drop((w3 * Dr) %*% b3)), unname(drop(w3 * (X %*% b3))), tolerance = 1e-12)
    expect_equal(unname(design_statistic(w3 * Dr, "sum", by = d3$g)), unname(rowsum(w3 * X, d3$g)), tolerance = 1e-12)
    expect_equal(unname(design_statistic(Dr, "sum", by = d3$f)), unname(rowsum(X, d3$f)), tolerance = 1e-12)
}
# the reduced design is kept for the next values; option xtx.fold = FALSE
# turns folding off; a value per row is not folded
Dr1 <- design_replace(D3, list(a = 0.3, "splines::ns(a, 4)" = eval(pv3[[3L]], list(a = 0.3))))
Dr2 <- design_replace(D3, list(a = 0.6, "splines::ns(a, 4)" = eval(pv3[[3L]], list(a = 0.6))))
expect_identical(XtX:::xtx_fold_of(Dr1)$red, XtX:::xtx_fold_of(Dr2)$red)
old <- options(xtx.fold = FALSE)
expect_null(design_replace(D3, list(a = 0.3))$fold)
options(old)
expect_null(design_replace(D3, list(a = runif(n)))$fold)
# a copy of a folded design with other variables ignores the fold
Dc <- Dr1
Dc$vars$z <- Dc$vars$z + 1
expect_null(XtX:::xtx_fold_of(Dc))
# a design of the fast path of a plan (variables in a list, the terms in the
# plan): replaced and folded as well
invisible(design_matrix(fit3, newdata = d3))
Df <- design_matrix(fit3, newdata = d3)
Drf <- design_replace(Df, list(a = 0.4, "splines::ns(a, 4)" = eval(pv3[[3L]], list(a = 0.4))))
Xf <- stats::model.matrix(fit3, data = transform(d3, a = 0.4))
expect_equal(unname(as.matrix(Drf)), unname(Xf), tolerance = 0)
expect_equal(unname(drop(Drf %*% b3)), unname(drop(Xf %*% b3)), tolerance = 1e-12)

# A factor set to one level for every row is folded too: each column of its
# terms is a column of the reduced design times the entry of that level's
# row of the contrast the term uses (contrasts in one term, all levels in
# another, as for a factor without a main effect).
# the dense design of new data, from the terms and levels of the fit
mm_new <- function(fit, nd) {
    tt <- delete.response(terms(fit))
    stats::model.matrix(tt, stats::model.frame(tt, nd, xlev = fit$xlevels), contrasts.arg = fit$contrasts)
}
set.seed(93)
n <- 240L
d4 <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    f = gl(4, 60),
    g = factor(sample(c("p", "q", "r"), n, TRUE)),
    h = factor(sample(c("s", "t"), n, TRUE)),
    l = sample(c(TRUE, FALSE), n, TRUE)
)
forms <- list(y ~ x * f + g + f:z, y ~ x:f + z + g, y ~ x * f * g, y ~ splines::ns(x, 3) * f + l * z + h)
for (fo in forms) {
    fit4 <- lm(fo, data = d4, contrasts = if (identical(fo, forms[[3L]])) list(f = "contr.sum") else NULL)
    D4 <- design_matrix(fit4, newdata = d4)
    b4 <- rnorm(ncol(D4))
    w4 <- runif(n)
    for (lev in levels(d4$f)) {
        Dr <- design_replace(D4, list(f = factor(lev, levels = levels(d4$f))))
        info <- paste(deparse(fo), "f =", lev)
        expect_false(is.null(XtX:::xtx_fold_of(Dr)), info = info)
        X <- mm_new(fit4, transform(d4, f = factor(lev, levels = levels(d4$f))))
        expect_equal(unname(as.matrix(Dr)), unname(X), tolerance = 0, info = info)
        expect_equal(unname(drop(Dr %*% b4)), unname(drop(X %*% b4)), tolerance = 1e-12, info = info)
        expect_equal(
            unname(design_statistic(w4 * Dr, "sum", by = d4$g)),
            unname(rowsum(w4 * X, d4$g)),
            tolerance = 1e-12,
            info = info
        )
    }
}
# a logical variable (a factor of the design) and a factor folded with a
# numeric variable
fit5 <- lm(y ~ splines::ns(x, 3) * f + l * z + h, data = d4)
D5 <- design_matrix(fit5, newdata = d4)
b5 <- rnorm(ncol(D5))
pv5 <- attr(terms(fit5), "predvars")
Dr <- design_replace(
    D5,
    list(
        l = factor("TRUE", levels = c("FALSE", "TRUE")),
        f = factor("3", levels = levels(d4$f)),
        "splines::ns(x, 3)" = eval(pv5[[3L]], list(x = 0.2))
    )
)
X <- mm_new(fit5, transform(d4, l = TRUE, f = factor("3", levels = levels(d4$f)), x = 0.2))
expect_false(is.null(XtX:::xtx_fold_of(Dr)))
expect_equal(unname(drop(Dr %*% b5)), unname(drop(X %*% b5)), tolerance = 1e-12)
expect_equal(unname(design_statistic(Dr, "sum", by = d4$g)), unname(rowsum(X, d4$g)), tolerance = 1e-12)

# xtx_struct_ok() of a replaced design reuses the scans of the variables it
# shares with a design already checked and scans only the replaced ones; the
# verdict is that of a full scan, whether a replaced value declines the
# design (not finite, a missing or out-of-range factor code, a magnitude
# out of the bounds alone or in a product with a variable not replaced) or
# repairs a design that the base declined.
set.seed(93)
n <- 5000L
d6 <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    u = rnorm(n),
    f = gl(5, n / 5),
    g = factor(sample(c("p", "q", "r"), n, TRUE))
)
fo6 <- y ~ x * f + x:z + u + g
full_ok <- function(D) .Call(XtX:::C_xtx_struct_ok, D$setup, D$vars, 2^23, NULL)[[1L]]
with_val <- function(v, pos, val) {
    v[pos] <- val
    v
}
bad_code <- function(f, pos, code) {
    v <- unclass(f)
    v[pos] <- code
    structure(v, levels = levels(f), class = "factor")
}
cases <- list(
    finite = list(x = rnorm(n)),
    finite_factor = list(x = rnorm(n), f = factor(rep("3", n), levels = levels(d6$f))),
    inf = list(x = with_val(rnorm(n), 4097L, Inf)),
    nan = list(x = with_val(rnorm(n), n, NaN)),
    na = list(u = with_val(rnorm(n), 1L, NA)),
    large = list(u = with_val(rnorm(n), 9L, 1e60)),
    small = list(u = with_val(rnorm(n), 9L, 1e-60)),
    zero = list(u = with_val(rnorm(n), 9L, 0)),
    product = list(x = with_val(rnorm(n), 7L, 1e30), z = with_val(rnorm(n), 9L, 1e30)),
    x_large = list(x = with_val(rnorm(n), 7L, 1e30)),
    factor_na = list(f = with_val(d6$f, 3L, NA)),
    factor_high = list(g = bad_code(d6$g, n, 4L)),
    factor_low = list(g = bad_code(d6$g, 1L, 0L))
)
bases <- list(
    ok = d6,
    z_large = transform(d6, z = with_val(z, 9L, 1e30)),
    xz_large = transform(d6, x = with_val(x, 7L, 1e30), z = with_val(z, 9L, 1e30)),
    x_inf = transform(d6, x = with_val(x, 2L, Inf)),
    f_na = transform(d6, f = with_val(f, 2L, NA))
)
p6 <- design_matrix(fo6, d6)
for (bn in names(bases)) {
    D <- design_matrix(p6, bases[[bn]])
    expect_identical(XtX:::xtx_struct_ok(D), full_ok(D), info = bn)
    expect_false(is.null(D$cache$struct_scan), info = bn)
    for (cn in names(cases)) {
        info <- paste("base", bn, "case", cn)
        Dr <- design_replace(D, cases[[cn]])
        expect_false(is.null(Dr$cache$struct_scan), info = info)
        ref <- full_ok(Dr)
        expect_identical(XtX:::xtx_struct_ok(Dr), ref, info = info)
        # the same verdict as the design of the data with these values
        nd <- bases[[bn]]
        for (v in names(cases[[cn]])) {
            nd[[v]] <- cases[[cn]][[v]]
        }
        expect_identical(ref, full_ok(design_matrix(p6, nd)), info = info)
    }
}
# the expected verdicts on the base that passes, and repairs of the bases
# that do not: a replaced variable that declined the base
D <- design_matrix(p6, d6)
XtX:::xtx_struct_ok(D)
ok_cases <- vapply(cases, function(v) XtX:::xtx_struct_ok(design_replace(D, v)), NA)
expect_identical(names(ok_cases)[ok_cases], c("finite", "finite_factor", "zero", "x_large"))
# (x_large declines the base whose z is large: their product in x:z)
Dz <- design_matrix(p6, bases$z_large)
expect_true(XtX:::xtx_struct_ok(Dz))
expect_false(XtX:::xtx_struct_ok(design_replace(Dz, cases$x_large)))
for (bn in c("xz_large", "x_inf", "f_na")) {
    Db <- design_matrix(p6, bases[[bn]])
    expect_false(XtX:::xtx_struct_ok(Db), info = bn)
    v <- substr(bn, 1L, 1L)
    expect_true(XtX:::xtx_struct_ok(design_replace(Db, setNames(list(d6[[v]]), v))), info = bn)
    expect_false(XtX:::xtx_struct_ok(design_replace(Db, list(u = d6$u))), info = bn)
}
# a checked design hands its scans on to its replacements (a design is
# checked at its first structured operation: here, explicitly); a design not yet
# checked (its cache emptied here) hands on nothing; and the products of
# replaced designs agree with the dense ones; a folded design's reduced
# design too
D <- design_matrix(p6, d6)
expect_true(is.null(D$cache$struct_scan))
invisible(XtX:::xtx_struct_ok(D))
expect_false(is.null(D$cache$struct_scan))
expect_false(is.null(design_replace(D, list(x = d6$x))$cache$struct_scan))
D0 <- design_matrix(p6, d6)
rm(list = ls(D0$cache), envir = D0$cache)
expect_true(is.null(design_replace(D0, list(x = d6$x))$cache$struct_scan))
b6 <- rnorm(ncol(D))
for (cn in c("finite", "finite_factor", "product")) {
    Dr <- design_replace(D, cases[[cn]])
    X <- as.matrix(Dr)
    expect_equal(unname(crossprod(Dr, d6$y)), unname(crossprod(X, d6$y)), tolerance = 1e-10, info = cn)
    expect_equal(unname(drop(Dr %*% b6)), unname(drop(X %*% b6)), tolerance = 1e-10, info = cn)
}
Dr <- design_replace(D, list(x = with_val(rnorm(n), 5L, 1e45), f = factor("2", levels = levels(d6$f))))
fo <- XtX:::xtx_fold_of(Dr)
expect_false(is.null(fo))
expect_false(is.null(fo$red$cache$struct_scan))
expect_identical(XtX:::xtx_struct_ok(fo$red), full_ok(fo$red))
expect_identical(XtX:::xtx_struct_ok(Dr), full_ok(Dr))
