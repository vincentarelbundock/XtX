## design_statistic(x, stat, by, weights): the one path to column sums and means, in
## memory and on DuckDB. Ungrouped (a vector, one value per column) and
## grouped (a G x k matrix, or a list of them), with weights, against plain R
## on the dense matrix: colSums(), colMeans() and rowsum().
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

## values equal up to rounding, attributes checked apart
same <- function(a, b, info = NULL) expect_equal(a, b, check.attributes = FALSE, info = info)

set.seed(101)
n <- 300
d <- data.frame(
    id = seq_len(n),
    y = rnorm(n),
    x = rnorm(n),
    w = runif(n, 0.5, 2),
    f = factor(sample(c("p", "q", "r"), n, TRUE)),
    a = sample(c(2L, 5L, 3L, 1L, 4L), n, TRUE),
    b = sample(1:3, n, TRUE)
)
fo <- y ~ x + f
D <- design_matrix(fo, d)
X <- as.matrix(D)
w <- d$w

## designs of numeric variables only, summed by group a few columns at a
## time (every number of columns left over), the counts by column too:
## each sum over its rows in row order, as rowsum() adds them
old_threads <- options(xtx.threads = 1)
for (p in 1:9) {
    dn <- as.data.frame(matrix(rnorm(n * p), n, p))
    Dn <- design_matrix(reformulate(names(dn)), dn)
    Xn <- as.matrix(Dn)
    for (icpt in c(TRUE, FALSE)) {
        Dk <- if (icpt) Dn else Dn[, -1L]
        Xk <- if (icpt) Xn else Xn[, -1L, drop = FALSE]
        info <- paste(p, "variables, intercept:", icpt)
        expect_identical(unname(design_statistic(Dk, "sum", by = d$a)), unname(rowsum(Xk, d$a)), info = info)
        expect_identical(unname(design_statistic(w * Dk, "sum", by = d$a)), unname(rowsum(w * Xk, d$a)), info = info)
        expect_identical(
            unname(design_statistic(Dk, "mean", by = d$a)),
            unname(rowsum(Xk, d$a) / as.double(table(d$a))),
            info = info
        )
    }
}
options(old_threads)

g <- design_groups(D, d["a"])
g2 <- design_groups(D, d["b"])
lv <- g$levels$a
expect_identical(lv, 1:5)
rn <- as.character(lv)
ng <- as.vector(table(d$a))

## ---- 1. ungrouped, a design ----
same(design_statistic(D, "sum"), colSums(X))
same(design_statistic(D, "mean"), colMeans(X))
expect_identical(design_statistic(D, "sum"), colSums(D))
expect_identical(design_statistic(D, "mean"), colMeans(D))
expect_identical(names(design_statistic(D, "sum")), colnames(D))
expect_identical(names(design_statistic(D, "mean")), colnames(D))
## stat defaults to "sum"
expect_identical(design_statistic(D), design_statistic(D, "sum"))
## a scaled design and a difference of two designs
same(design_statistic(w * D, "sum"), colSums(w * X))
D1 <- design_matrix(fo, transform(d, x = x + 1))
X1 <- as.matrix(D1)
same(design_statistic(w * D1 - D, "mean"), colMeans(w * X1 - X))

## ---- 2. ungrouped, weights ----
same(design_statistic(D, "sum", weights = w), colSums(w * X))
same(design_statistic(D, "mean", weights = w), colSums(w * X) / sum(w))
expect_identical(names(design_statistic(D, "mean", weights = w)), colnames(D))
## the weights are not the scale of the design
same(design_statistic(w * D, "mean"), colSums(w * X) / n)
expect_false(isTRUE(all.equal(
    unname(design_statistic(w * D, "mean")),
    unname(design_statistic(D, "mean", weights = w))
)))

## ---- 3. ungrouped, columns in memory ----
v <- design_statistic(d$y, "sum")
expect_identical(length(v), 1L)
same(v, sum(d$y))
same(design_statistic(d$y, "mean"), mean(d$y))
Mx <- cbind(a = d$y, b = d$x)
expect_identical(names(design_statistic(Mx, "sum")), c("a", "b"))
same(design_statistic(Mx, "sum"), colSums(Mx))
same(design_statistic(Mx, "mean"), colMeans(Mx))
Fx <- d[c("y", "x")]
expect_identical(names(design_statistic(Fx, "sum")), c("y", "x"))
same(design_statistic(Fx, "sum"), colSums(Fx))
same(design_statistic(Fx, "mean"), colMeans(Fx))
Lx <- list(a = d$y, b = d$x)
expect_identical(names(design_statistic(Lx, "sum")), c("a", "b"))
same(design_statistic(Lx, "sum"), c(sum(d$y), sum(d$x)))
same(design_statistic(Lx, "mean"), c(mean(d$y), mean(d$x)))
## a number in a list is a constant column
Lc <- list(a = d$y, one = 1)
expect_identical(names(design_statistic(Lc, "sum")), c("a", "one"))
expect_equal(design_statistic(Lc, "sum"), c(a = sum(d$y), one = n))
expect_equal(design_statistic(Lc, "mean"), c(a = mean(d$y), one = 1))
## with weights
same(design_statistic(d$y, "sum", weights = w), sum(w * d$y))
same(design_statistic(d$y, "mean", weights = w), sum(w * d$y) / sum(w))
same(design_statistic(Mx, "sum", weights = w), colSums(w * Mx))
same(design_statistic(Mx, "mean", weights = w), colSums(w * Mx) / sum(w))
same(design_statistic(Fx, "sum", weights = w), colSums(w * Fx))
expect_equal(design_statistic(Lc, "sum", weights = w), c(a = sum(w * d$y), one = sum(w)))
expect_equal(design_statistic(Lc, "mean", weights = w), c(a = sum(w * d$y) / sum(w), one = 1))
## no na.rm: a missing value propagates, col_ifelse() drops it
yn <- d$y
yn[7] <- NA
expect_true(is.na(design_statistic(yn, "sum")))
same(design_statistic(col_ifelse(is.na(yn), 0, yn), "sum"), sum(yn, na.rm = TRUE))

## ---- 4. grouped by a grouping ----
S <- design_statistic(D, "sum", by = g)
expect_true(is.matrix(S))
same(S, rowsum(X, factor(d$a, levels = lv)))
same(S, rowsum(X, d$a))
expect_identical(dimnames(S), list(rn, colnames(D)))
Mn <- design_statistic(D, "mean", by = g)
same(Mn, rowsum(X, factor(d$a, levels = lv)) / ng)
expect_identical(dimnames(Mn), list(rn, colnames(D)))
## the default is the sum
expect_identical(design_statistic(D, by = g), S)
## a grouping by two variables: columns named by the design
g12 <- design_groups(D, d[c("a", "b")])
S12 <- design_statistic(D, "sum", by = g12)
expect_identical(nrow(S12), g12$G)
expect_identical(colnames(S12), colnames(D))
same(colSums(S12), colSums(X))

## ---- 5. grouped, weights ----
same(design_statistic(D, "sum", by = g, weights = w), rowsum(w * X, d$a))
Mw <- design_statistic(D, "mean", by = g, weights = w)
same(Mw, rowsum(w * X, d$a) / drop(rowsum(w, d$a)))
expect_identical(dimnames(Mw), list(rn, colnames(D)))
## scaling the design is not weighting the statistic
Ms <- design_statistic(w * D, "mean", by = g)
same(Ms, rowsum(w * X, d$a) / ng)
expect_false(isTRUE(all.equal(unname(Ms), unname(Mw))))
## for a sum the two are the same value
same(design_statistic(w * D, "sum", by = g), design_statistic(D, "sum", by = g, weights = w))

## ---- 6. by: a plain vector, bare codes, a list of groupings ----
same(design_statistic(D, "sum", by = d$f), rowsum(X, d$f))
same(design_statistic(D, "mean", by = d$f), rowsum(X, d$f) / as.vector(table(d$f)))
expect_identical(rownames(design_statistic(D, "sum", by = d$f)), levels(d$f))
same(design_statistic(D, "sum", by = d$a), rowsum(X, d$a))
same(design_statistic(D, "sum", by = d$f, weights = w), rowsum(w * X, d$f))
same(design_statistic(D, "mean", by = d$f, weights = w), rowsum(w * X, d$f) / drop(rowsum(w, d$f)))
same(design_statistic(d$y, "sum", by = d$f), rowsum(d$y, d$f))
## bare codes
cd <- key_codes(design_key(D, "a", d))$codes
expect_inherits(cd, "xtx_codes")
same(design_statistic(D, "sum", by = cd), rowsum(X, d$a))
same(design_statistic(D, "mean", by = cd), rowsum(X, d$a) / ng)
same(design_statistic(d$y, "sum", by = cd), rowsum(d$y, d$a))
same(design_statistic(d$y, "mean", by = cd), rowsum(d$y, d$a) / ng)
same(design_statistic(D, "sum", by = cd, weights = w), rowsum(w * X, d$a))
same(design_statistic(D, "mean", by = cd, weights = w), rowsum(w * X, d$a) / drop(rowsum(w, d$a)))
expect_identical(colnames(design_statistic(D, "sum", by = cd)), colnames(D))
## a difference of two designs, and a scaled one, by bare codes: as by a grouping
same(design_statistic(D1 - D, "sum", by = cd), rowsum(X1 - X, d$a))
same(design_statistic(w * D1 - D, "sum", by = cd), rowsum(w * X1 - X, d$a))
same(design_statistic(D1 - D, "mean", by = cd), rowsum(X1 - X, d$a) / ng)
same(design_statistic(D1 - D, "sum", by = cd), design_statistic(D1 - D, "sum", by = g))
same(design_statistic(D1 - D, "sum", by = cd, weights = w), rowsum(w * (X1 - X), d$a))
same(design_statistic(D1 - D, "mean", by = cd, weights = w), rowsum(w * (X1 - X), d$a) / drop(rowsum(w, d$a)))
expect_identical(colnames(design_statistic(D1 - D, "sum", by = cd)), colnames(D))
## a list of two groupings: one matrix each, from one pass
L <- design_statistic(D, "sum", by = list(g, g2))
expect_true(is.list(L))
expect_identical(length(L), 2L)
same(L[[1L]], design_statistic(D, "sum", by = g))
same(L[[2L]], rowsum(X, d$b))
Lm <- design_statistic(D, "mean", by = list(g, g2))
same(Lm[[1L]], design_statistic(D, "mean", by = g))
same(Lm[[2L]], rowsum(X, d$b) / as.vector(table(d$b)))
Lw <- design_statistic(D, "sum", by = list(g, g2), weights = w)
same(Lw[[1L]], rowsum(w * X, d$a))
same(Lw[[2L]], rowsum(w * X, d$b))
Lwm <- design_statistic(D, "mean", by = list(g, g2), weights = w)
same(Lwm[[2L]], rowsum(w * X, d$b) / drop(rowsum(w, d$b)))

## ---- 7. columns with a grouping ----
same(design_statistic(d$y, "sum", by = g), rowsum(d$y, d$a))
expect_identical(dim(design_statistic(d$y, "sum", by = g)), c(g$G, 1L))
same(design_statistic(d$y, "mean", by = g), rowsum(d$y, d$a) / ng)
same(design_statistic(cbind(d$y, d$x), "sum", by = g), rowsum(cbind(d$y, d$x), d$a))
same(design_statistic(d[c("y", "x")], "sum", by = g), rowsum(cbind(d$y, d$x), d$a))
same(design_statistic(list(d$y, d$x), "sum", by = g), rowsum(cbind(d$y, d$x), d$a))
## a column name, resolved against the design of the grouping
same(design_statistic("y", "sum", by = g), rowsum(d$y, d$a))
same(design_statistic(c("y", "x"), "sum", by = g), rowsum(cbind(d$y, d$x), d$a))
## the constant 1: counts, and weight totals
same(design_statistic(1, "sum", by = g)[, 1], ng)
same(design_statistic(1, "sum", by = g, weights = w)[, 1], drop(rowsum(w, d$a)))
same(design_statistic(1, "mean", by = g)[, 1], rep(1, g$G))
## names without a grouping need a design
expect_error(design_statistic("y", "sum"), "need a design: use `with(D, y)`", fixed = TRUE)

## ---- 8. zero weights, missing values ----
w0 <- w
w0[d$a == 3L] <- 0
M0 <- design_statistic(D, "mean", by = g, weights = w0)
expect_true(all(is.nan(M0["3", ])))
expect_true(all(is.finite(M0[rn != "3", ])))
expect_true(all(is.nan(design_statistic(d$y, "mean", by = g, weights = w0)["3", ])))
expect_true(is.nan(design_statistic(d$y, "mean", weights = rep(0, n))))
## a missing value reaches its group's sum only
bad <- match(d$a[7], lv)
Sn <- design_statistic(yn, "sum", by = g)
expect_true(is.na(Sn[bad, 1L]))
expect_true(all(is.finite(Sn[-bad, 1L])))
same(Sn[-bad, 1L], rowsum(yn, d$a)[-bad, 1L])
Mn7 <- design_statistic(yn, "mean", by = g)
expect_true(is.na(Mn7[bad, 1L]))
## a group with no row: sums to zero, the mean is NaN
gl <- design_groups(D, d["a"], levels = data.frame(a = c(1:5, 9L)))
Sl <- design_statistic(D, "sum", by = gl)
expect_true(all(Sl["9", ] == 0))
expect_true(all(is.nan(design_statistic(D, "mean", by = gl)["9", ])))

## ---- 9. the shape depends on `by` only ----
shape <- function(r) {
    if (is.list(r)) {
        paste("list of", paste(vapply(r, function(m) if (is.matrix(m)) "matrix" else "other", ""), collapse = ","))
    } else if (is.matrix(r)) {
        "matrix"
    } else if (is.null(dim(r))) {
        "vector"
    } else {
        "other"
    }
}
for (by in list(NULL, g, list(g, g2), d$f)) {
    for (ww in list(NULL, w)) {
        s <- design_statistic(D, "sum", by = by, weights = ww)
        m <- design_statistic(D, "mean", by = by, weights = ww)
        expect_identical(shape(s), shape(m))
        expect_identical(dim(s), dim(m))
        expect_identical(is.list(s), is.list(m))
    }
}
expect_identical(shape(design_statistic(D, "sum")), "vector")
expect_identical(shape(design_statistic(D, "mean", weights = w)), "vector")
expect_identical(shape(design_statistic(D, "sum", by = g)), "matrix")
expect_identical(shape(design_statistic(D, "mean", by = g, weights = w)), "matrix")
expect_identical(shape(design_statistic(D, "sum", by = list(g, g2))), "list of matrix,matrix")
expect_identical(shape(design_statistic(D, "mean", by = list(g, g2), weights = w)), "list of matrix,matrix")

## ---- 10. errors ----
expect_error(design_statistic(D, "median"))
expect_error(design_statistic(D, c("sum", "mean")))
expect_error(design_statistic(D, "su"))
expect_error(design_statistic(D, "n"))
expect_error(design_statistic("y", "sum"), "need a design")
expect_error(design_statistic(D, "sum", weights = cbind(w, w)), "`weights` must be one column")
expect_error(design_statistic(D, "sum", by = g, weights = cbind(w, w)), "`weights` must be one column")
expect_error(design_statistic(D, "sum", weights = w[-1]), "`weights` must have one value per row")
## (the weights are `weights`, as in Python; xtx#yxcr)
expect_identical(names(formals(design_statistic)), c("x", "stat", "by", "weights"))
ha <- d$f
ha[3] <- NA
expect_error(design_statistic(D, "sum", by = ha), "missing values")
expect_error(design_statistic(d$y, "mean", by = ha), "missing values")
expect_error(design_statistic(D, "sum", by = d$f[-1]), "one value per row")
expect_error(design_statistic(D, "sum", by = list()), "empty list")
expect_error(design_statistic(D, "sum", by = list(d$f)), "made by design_groups")
## the removed forms
expect_error(colSums(D, group = g), "design_statistic")
expect_error(colMeans(D, group = g), "design_statistic")
expect_error(rowSums(D, group = g), "unused argument")
expect_error(colSums(X, group = g))
expect_false(any(c("group_sums", "group_means", "col_sums", "design_group_sums") %in% getNamespaceExports("XtX")))
expect_true("design_statistic" %in% getNamespaceExports("XtX"))

## ---- 11. on DuckDB: the same results, up to rounding ----
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}

con <- test_con()
DBI::dbWriteTable(con, "d", d)
R <- design_matrix(fo, con, table = "d")
wr <- design_column(R, "w")
yr <- design_column(R, "y")
xr <- design_column(R, "x")
expect_identical(colnames(R), colnames(D))

## ungrouped, a design
expect_equal(design_statistic(R, "sum"), design_statistic(D, "sum"))
expect_equal(design_statistic(R, "mean"), design_statistic(D, "mean"))
expect_identical(names(design_statistic(R, "sum")), colnames(R))
expect_equal(design_statistic(R, "sum"), colSums(R))
## ungrouped, weights as a column name and as a remote column
for (wn in list("w", wr)) {
    expect_equal(design_statistic(R, "sum", weights = wn), colSums(w * X), check.attributes = FALSE)
    expect_equal(design_statistic(R, "mean", weights = wn), colSums(w * X) / sum(w), check.attributes = FALSE)
    expect_identical(names(design_statistic(R, "mean", weights = wn)), colnames(R))
}
expect_equal(design_statistic("w" * R, "mean"), colSums(w * X) / n, check.attributes = FALSE)

## ungrouped, remote columns
expect_equal(design_statistic(yr, "sum"), sum(d$y), check.attributes = FALSE)
expect_equal(design_statistic(yr, "mean"), mean(d$y), check.attributes = FALSE)
Lr <- design_statistic(list(a = yr, b = xr), "sum")
expect_identical(names(Lr), c("a", "b"))
expect_equal(Lr, c(a = sum(d$y), b = sum(d$x)))
expect_equal(design_statistic(list(a = yr, b = xr), "mean"), c(a = mean(d$y), b = mean(d$x)))
expect_equal(design_statistic(list(a = yr, one = 1), "sum"), c(a = sum(d$y), one = n))
expect_equal(design_statistic(yr, "sum", weights = wr), sum(w * d$y), check.attributes = FALSE)
expect_error(design_statistic(yr, "sum", weights = "w"), "need a design")
expect_equal(design_statistic(yr, "mean", weights = wr), sum(w * d$y) / sum(w), check.attributes = FALSE)

## grouped, by a remote grouping
gr <- design_groups(R, "a")
gr2 <- design_groups(R, "b")
expect_equal(design_statistic(R, "sum", by = gr), design_statistic(D, "sum", by = g))
expect_equal(design_statistic(R, "mean", by = gr), design_statistic(D, "mean", by = g))
expect_identical(dimnames(design_statistic(R, "sum", by = gr)), dimnames(design_statistic(D, "sum", by = g)))
same(design_statistic(R, "sum", by = gr), rowsum(X, d$a))
same(design_statistic(R, "mean", by = gr), rowsum(X, d$a) / ng)
## weights as a column name and as a remote column
for (wn in list("w", wr)) {
    same(design_statistic(R, "sum", by = gr, weights = wn), rowsum(w * X, d$a))
    same(design_statistic(R, "mean", by = gr, weights = wn), rowsum(w * X, d$a) / drop(rowsum(w, d$a)))
    expect_identical(dimnames(design_statistic(R, "mean", by = gr, weights = wn)), list(rn, colnames(R)))
}
## scaling is not weighting
same(design_statistic("w" * R, "mean", by = gr), rowsum(w * X, d$a) / ng)
## remote columns by a grouping
same(design_statistic("y", "sum", by = gr), rowsum(d$y, d$a))
same(design_statistic(yr, "mean", by = gr), rowsum(d$y, d$a) / ng)
same(design_statistic(1, "sum", by = gr)[, 1], ng)
same(design_statistic(1, "sum", by = gr, weights = "w")[, 1], drop(rowsum(w, d$a)))
## a list of two remote groupings
Lr2 <- design_statistic(R, "sum", by = list(gr, gr2))
expect_true(is.list(Lr2))
expect_identical(length(Lr2), 2L)
same(Lr2[[1L]], rowsum(X, d$a))
same(Lr2[[2L]], rowsum(X, d$b))
Lr2m <- design_statistic(R, "mean", by = list(gr, gr2))
same(Lr2m[[2L]], rowsum(X, d$b) / as.vector(table(d$b)))
Lr2w <- design_statistic(R, "sum", by = list(gr, gr2), weights = "w")
same(Lr2w[[1L]], rowsum(w * X, d$a))
same(Lr2w[[2L]], rowsum(w * X, d$b))
## a column name, without weights
same(design_statistic(R, "sum", by = "a"), rowsum(X, d$a))
same(design_statistic(R, "mean", by = "a"), rowsum(X, d$a) / ng)
same(design_statistic(R, "sum", by = "b"), rowsum(X, d$b))
same(design_statistic(R, "sum", by = DBI::SQL("a % 2")), rowsum(X, d$a %% 2L))

## remote bare codes (key_codes() of a design_subset() key, as in
## test_exports_fitting.R; no row of d has a missing key, so no row is dropped)
kr <- design_key(R, "a")
s2 <- design_subset(R, !is.na(kr), list(k = kr, y = yr))
cdr <- key_codes(s2$cols$k)$codes
same(design_statistic(s2$x, "sum", by = cdr), rowsum(X, d$a))
same(design_statistic(s2$x, "mean", by = cdr), rowsum(X, d$a) / ng)
same(design_statistic(s2$cols$y, "sum", by = cdr), rowsum(d$y, d$a))
same(design_statistic(s2$x, "mean", by = cdr, weights = "w"), rowsum(w * X, d$a) / drop(rowsum(w, d$a)))

## a missing value (NULL) propagates in every position of a list of columns
ym <- col_ifelse(design_column(R, "id") == 7, NA, yr)
expect_true(is.na(design_statistic(ym, "sum")))
Lm <- design_statistic(list(n = !is.na(ym), bad = ym, ok = col_ifelse(is.na(ym), 0, ym), one = 1), "sum")
expect_identical(names(Lm), c("n", "bad", "ok", "one"))
expect_equal(unname(Lm[c("n", "ok", "one")]), c(n - 1, sum(d$y[-7]), n))
expect_true(is.na(Lm[["bad"]]))
expect_true(is.na(design_statistic(list(a = yr, bad = ym), "mean")[["bad"]]))

## shape on a remote design
for (by in list(NULL, gr, list(gr, gr2), "a")) {
    s <- design_statistic(R, "sum", by = by)
    m <- design_statistic(R, "mean", by = by)
    expect_identical(shape(s), shape(m))
    expect_identical(dim(s), dim(m))
}

## errors on a remote design
expect_error(design_statistic(R, "median"))
expect_error(design_statistic("y", "sum"), "need a design")
expect_error(design_statistic(R, "sum", by = 1:3), "column name")
expect_error(design_statistic(R, "sum", by = d$a), "column name")
expect_error(design_statistic(R, "sum", weights = cbind(w, w)))
expect_error(colSums(R, group = gr), "design_statistic")
expect_error(rowSums(R, group = gr), "unused argument")

## ---- the weighted mean by a column name on a remote design ----
## (WATCH: the code may make this single case an error; adjust to the final
## behaviour)
Mwr <- design_statistic(R, "mean", by = "a", weights = "w")
same(Mwr, rowsum(w * X, d$a) / drop(rowsum(w, d$a)))

test_con_done(con)
