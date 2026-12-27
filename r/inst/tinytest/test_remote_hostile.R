## Remote designs on columns with hostile names: a column name is always a
## quoted identifier, never SQL, and never confused with the columns that
## XtX adds itself (kata hpmx).
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

con <- test_con()
same <- function(a, b, tol = 1e-9) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))
bq <- function(x) paste0("`", gsub("`", "\\\\`", x), "`")

## names that are SQL, quotes, keywords, spaces, unicode, or the aliases of
## internal columns
set.seed(11)
n <- 60
nm <- c('a"b', "x;DROP TABLE t;--", "my col", "select", "é", "a`b", "__xtx_c0", "__xtx_y1", "__xtx_n")
d <- data.frame(y = rnorm(n))
for (v in nm) {
    d[[v]] <- rnorm(n)
}
d[["__xtx_g"]] <- sample(1:3, n, TRUE)
d[["__xtx_w"]] <- runif(n, 0.5, 2)
d[['f"ac']] <- sample(c("p", "q'", 'r"'), n, TRUE)
tabs <- c("xtx_hostile_t", 'we"ird;tab')
for (tb in tabs) {
    DBI::dbWriteTable(con, tb, d, overwrite = TRUE)
}
fo <- stats::as.formula(paste(
    "y ~",
    paste(bq(c(nm, 'f"ac')), collapse = " + "),
    "+ log(`__xtx_w`) + I(`my col` * 2):`__xtx_n`"
))
M <- design_matrix(fo, d)
X <- as.matrix(M)
w <- d[["__xtx_w"]]
g <- d[["__xtx_g"]]

for (tb in tabs) {
    for (mode in c(FALSE, TRUE)) {
        info <- paste(tb, mode)
        op <- options(xtx.remote_compress = mode)
        D <- design_matrix(fo, con, table = tb)
        expect_identical(colnames(D), colnames(M), info = info)
        expect_true(same(crossprod(D), crossprod(M)), info = paste(info, "X'X"))
        expect_true(same(crossprod(D, "__xtx_w" * D), crossprod(M, w * X)), info = paste(info, "X'WX"))
        expect_true(same(crossprod(D, '__xtx_y1'), crossprod(M, d[["__xtx_y1"]])), info = paste(info, "X'y"))
        expect_true(same(colSums("__xtx_w" * D), colSums(w * X)), info = paste(info, "colSums"))
        expect_true(
            same(
                design_statistic(D, "mean", by = "__xtx_g", weights = "__xtx_w"),
                rowsum(w * X, g) / as.vector(rowsum(w, g))
            ),
            info = paste(info, "by")
        )
        expect_true(
            same(design_statistic(D, "sum", by = 'f"ac'), rowsum(X, d[['f"ac']])),
            info = paste(info, "by text")
        )
        ## (each response name once with the odd table name: the names are quoted apart)
        for (z in if (tb == tabs[1]) {
            c("x;DROP TABLE t;--", 'a"b')
        } else if (mode) {
            'a"b'
        } else {
            "x;DROP TABLE t;--"
        }) {
            a <- XtX:::xtx_augmented_gram(D, design_column(D, z), weights = design_column(D, "__xtx_w"))
            b <- XtX:::xtx_augmented_gram(M, d[[z]], weights = w)
            expect_true(same(c(a$tss, a$xty), c(b$tss, b$xty)), info = paste(info, "moments", z))
        }
        r <- with(D, `my col` - `a"b`)
        expect_true(same(sort(as.vector(r)), sort(d[["my col"]] - d[['a"b']])), info = paste(info, "with"))
        b <- seq(-1, 1, length.out = ncol(D))
        fr <- as.data.frame(D %*% b, keep = c("x;DROP TABLE t;--", "a`b"), nm = "fit")
        o <- order(d[["x;DROP TABLE t;--"]])
        expect_true(same(fr$fit[order(fr[["x;DROP TABLE t;--"]])], (X %*% b)[o]), info = paste(info, "keep"))
        options(op)
    }
}
## no name was run as SQL
expect_true(all(tabs %in% DBI::dbListTables(con)))

## A term that SQL cannot compute is evaluated in R into a column added to
## the data: a column of the data with the name of that column was
## overwritten (__xtx_var2 here: y is variable 1, myf(x) variable 2).
myf <- function(x) x^2 + 1
d2 <- data.frame(y = rnorm(20), x = runif(20) + 1)
for (v in c("__xtx_var1", "__xtx_var2", "__xtx_eval1", "__xtx_eval_value")) {
    d2[[v]] <- rnorm(20)
}
DBI::dbWriteTable(con, "xtx_hostile_e", d2, overwrite = TRUE)
for (fo in list(y ~ myf(x) + `__xtx_var2` + `__xtx_var1`, y ~ `__xtx_eval1` + `__xtx_eval_value`)) {
    D <- suppressMessages(design_matrix(fo, con, table = "xtx_hostile_e"))
    expect_true(same(crossprod(D), crossprod(design_matrix(fo, d2))), info = deparse(fo))
}
## (in any ASCII case: DuckDB matches names regardless of it)
d5 <- data.frame(
    y = rnorm(20),
    x = runif(20) + 1,
    `__XTX_VAR2` = rnorm(20),
    `__Xtx_Eval1` = rnorm(20),
    check.names = FALSE
)
DBI::dbWriteTable(con, "xtx_hostile_e5", d5, overwrite = TRUE)
fo <- y ~ myf(x) + `__XTX_VAR2` + `__Xtx_Eval1`
D <- suppressMessages(design_matrix(fo, con, table = "xtx_hostile_e5"))
expect_true(same(crossprod(D), crossprod(design_matrix(fo, d5))))
f <- suppressMessages(design_frame(y ~ `__Xtx_Eval1`, con, table = "xtx_hostile_e5", weights = myf(x)))
expect_true(same(crossprod(f$x), crossprod(design_matrix(y ~ `__Xtx_Eval1`, d5))))
DBI::dbRemoveTable(con, "xtx_hostile_e5")
## (weights evaluated in R: __xtx_eval1)
f <- suppressMessages(design_frame(
    y ~ `__xtx_eval1` + `__xtx_eval_value`,
    con,
    table = "xtx_hostile_e",
    weights = myf(x)
))
expect_true(same(crossprod(f$x), crossprod(design_matrix(y ~ `__xtx_eval1` + `__xtx_eval_value`, d2))))
expect_true(same(as.vector(f$weights)[order(as.vector(f$x %*% c(0, 1, 0)))], myf(d2$x)[order(d2[["__xtx_eval1"]])]))
## (with(): __xtx_eval_value)
D <- design_matrix(y ~ `__xtx_eval_value`, con, table = "xtx_hostile_e")
r <- suppressMessages(with(D, myf(x)))
expect_true(same(
    crossprod(D, r * D),
    crossprod(
        design_matrix(y ~ `__xtx_eval_value`, d2),
        myf(d2$x) *
            as.matrix(design_matrix(y ~ `__xtx_eval_value`, d2))
    )
))

## D %*% b, col_compute() and lookups add columns named after a counter
## (__xtx_p<hex>_1, __xtx_f<hex>_1, __xtx_lk<hex>): a data column of that
## name was read in their place (DuckDB reads the first of two columns of
## one name)
k <- (XtX:::xtx_tmp$i %||% 0) + seq_len(60)
d3 <- data.frame(y = rnorm(30), x = rnorm(30), g = sample(1:3, 30, TRUE))
for (p in c("p", "f")) {
    for (j in k) {
        d3[[sprintf("__xtx_%s%08x_1", p, j)]] <- 1e6
    }
}
for (j in k) {
    d3[[sprintf("__xtx_lk%08x", j)]] <- 1e6
}
## (DuckDB matches names regardless of ASCII case)
for (j in k + 60L) {
    d3[[sprintf("__XTX_P%08X_1", j)]] <- 1e6
}
for (j in k + 60L) {
    d3[[sprintf("__Xtx_f%08x_1", j)]] <- 1e6
}
DBI::dbWriteTable(con, "xtx_hostile_n", d3, overwrite = TRUE)
D <- design_matrix(y ~ x, con, table = "xtx_hostile_n")
fit <- D %*% c(0.5, 2)
ref <- 0.5 + 2 * d3$x
expect_true(same(sort(as.vector(fit)), sort(ref)))
expect_true(same(sum(col_compute(fit) * 2), 2 * sum(ref)))
G <- design_groups(D, "g")
expect_true(same(sort(as.vector(G %*% c(10, 20, 30))), sort(c(10, 20, 30)[d3$g])))

## as.matrix() of scaled rows reads the scale as an added column, which a
## data column named __xtx_scale shadowed
d4 <- data.frame(y = rnorm(10), x = rnorm(10), w = runif(10), `__XTX_SCALE` = 100, check.names = FALSE)
DBI::dbWriteTable(con, "xtx_hostile_s", d4, overwrite = TRUE)
A <- as.matrix("w" * design_matrix(y ~ x, con, table = "xtx_hostile_s"))
B <- d4$w * as.matrix(design_matrix(y ~ x, d4))
expect_true(same(A[order(A[, 1L]), ], B[order(B[, 1L]), ]))

for (tb in c(tabs, "xtx_hostile_e", "xtx_hostile_n", "xtx_hostile_s")) {
    DBI::dbRemoveTable(con, tb)
}
test_con_done(con)
