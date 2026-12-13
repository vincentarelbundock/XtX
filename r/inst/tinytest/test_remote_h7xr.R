## Predictions of remote designs through the core SQL generator (Kata h7xr,
## xtx_sqlpred_*() in core/sql.c): the three ways a term's values are read
## (a list by the code, a test of each level for sparse columns, a joined
## VALUES table for text), the logical and ENUM codes, the selected columns
## of a design (select = TRUE), levels that need quoting, missing keys, and
## the core's refusal of an incomplete description. Same values as in memory.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
source("helpers.R")
library(XtX)

con <- test_con()
same <- function(a, b, tol = 1e-8) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

set.seed(20261209)
n <- 500
tl <- c("it's", "été", paste0("t", 1:10))
d <- data.frame(id = seq_len(n), x = rnorm(n), z = runif(n) + 0.5,
                e = factor(sample(c("p", "q", "r", "s"), n, TRUE), levels = c("s", "q", "p", "r", "unused")),
                h = sample(c("aa", "bb", "cc"), n, TRUE), b = sample(c(TRUE, FALSE), n, TRUE),
                tf = sample(tl, n, TRUE))
d$y <- rnorm(n)
d$e[5] <- NA
d$h[9] <- NA
d$b[13] <- NA
d$tf[17] <- NA
DBI::dbWriteTable(con, "d", d)
m <- DBI::dbReadTable(con, "d")
m <- m[order(m$id), ]
rownames(m) <- m$id

## values: dense and selected columns, every kind of key
check <- function(f, info) {
    D <- design_matrix(f, con, table = "d", na.action = stats::na.pass)
    M <- model.matrix(f, model.frame(f, m, na.action = stats::na.pass))
    rows <- as.integer(rownames(M))
    beta <- rnorm(ncol(M))
    p <- as.data.frame(D %*% beta, keep = "id")
    p <- p[order(p$id), ]
    ok <- !is.na(p$.fitted)
    expect_true(same(p$.fitted[ok], drop(M %*% beta)[match(p$id[ok], rows)]), info = paste(info, "dense"))
    ## the dummies of single levels and a few columns: sparse tests
    for (j in unique(c(1L, 2L, ncol(M), ncol(M) %/% 2 + 1L))) {
        pj <- as.data.frame(col_compute(design_columns(D, j)), keep = "id")
        pj <- pj[order(pj$id), ]
        i <- !is.na(pj[[2L]])
        expect_true(same(pj[[2L]][i], M[match(pj$id[i], rows), j]), info = paste(info, "column", j))
    }
    ## a selection with repeated columns, in another order
    sel <- c(ncol(M), 1L, ncol(M))
    ps <- as.data.frame(col_compute(design_columns(D, sel)), keep = "id")
    ps <- ps[order(ps$id), ]
    i <- stats::complete.cases(ps)
    expect_true(same(as.matrix(ps[i, -1L]), M[match(ps$id[i], rows), sel]), info = paste(info, "selection"))
    D
}
D1 <- check(~ x * e + h + b, "enum, text, logical")
check(~ tf + x:tf + z, "text with quotes and accents")
check(~ e:h + x:b + log(z), "interactions of factors")
check(~ 0 + tf:e, "factor cells, no intercept")

## the shape of the statements
B1 <- diag(ncol(D1))
nm <- colnames(D1)
one <- XtX:::xtx_sql_predict(D1, B1[, nm == "eq", drop = FALSE], select = TRUE)
expect_true(grepl("enum_code(", one$preds, fixed = TRUE))             # the code of an ENUM, in constant time
expect_true(grepl("^CAST\\(\\(enum_code\\(.*\\) \\+ 1\\) = [0-9]+ AS DOUBLE\\)$", one$preds))                              # a test of one level
expect_identical(one$joins, "")
dense <- XtX:::xtx_sql_predict(D1, matrix(rnorm(ncol(D1)), ncol = 1L))
expect_true(grepl("list_extract([", dense$preds, fixed = TRUE))       # a list of the values by the code
expect_true(grepl("(s.h) AS VARCHAR) = xtx_p1.k1", dense$joins, fixed = TRUE))   # h is text: joined
Dt <- design_matrix(~ tf, con, table = "d")
pt <- XtX:::xtx_sql_predict(Dt, matrix(rnorm(ncol(Dt)), ncol = 1L))
expect_true(grepl("^ LEFT JOIN \\(VALUES \\(", pt$joins))              # text: a joined table of the values
expect_true(grepl("'it''s'", pt$joins, fixed = TRUE))                 # quoted as the driver does
expect_true(grepl("xtx_p1.v1", pt$preds, fixed = TRUE))
expect_true(grepl("CAST((s.tf) AS VARCHAR) = xtx_p1.k1", pt$joins, fixed = TRUE) ||
            grepl("(s.tf) = xtx_p1.k1", pt$joins, fixed = TRUE))
## a column of zeros, and the selection of no term
expect_identical(XtX:::xtx_sql_predict(D1, matrix(0, ncol(D1), 2L))$preds[1L] != "", TRUE)

## levels that the type orders otherwise: the code is looked up in the type, a level the fit does not know is NULL
nd <- d[d$id %% 3 == 0, ]
nd$e <- factor(as.character(nd$e), levels = c("zz", "r", "p", "q", "s"))
DBI::dbWriteTable(con, "nd", nd)
ndm <- DBI::dbReadTable(con, "nd")
fit <- lm(y ~ x + e + h, m)
Dn <- suppressMessages(design_matrix(fit, newdata = con, table = "nd"))
pn <- XtX:::xtx_sql_predict(Dn, matrix(coef(fit), ncol = 1L))
expect_true(grepl("list_extract([", pn$preds, fixed = TRUE))
expect_true(grepl("NULL", pn$preds, fixed = TRUE))
p <- as.data.frame(Dn %*% coef(fit), keep = "id")
p <- p[order(p$id), ]
ref <- suppressWarnings(predict(fit, ndm[order(ndm$id), ]))
i <- !is.na(ref) & !is.na(p$.fitted)
expect_true(sum(i) > 100L)
expect_true(same(p$.fitted[i], ref[i]))

## the core refuses a description without the contrasts of a part that has columns
args <- XtX:::xtx_sql_args(D1)
np <- length(D1$sql_terms)
expect_error(.Call(XtX:::C_xtx_c_sql_predict, args, XtX:::xtx_sql_kw(D1), vector("list", length(D1$vars)),
                   rep(FALSE, length(D1$vars)), vector("list", length(D1$vars)), vector("list", np), vector("list", np),
                   vector("list", np), matrix(0, ncol(D1), 1L), FALSE), "incomplete")

test_con_done(con)
