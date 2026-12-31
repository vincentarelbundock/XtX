## The exported layer for package developers: design_parts(), plan_of()
## Only exported functions are called here (and base
## R / stats), in memory and on a DuckDB table.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

expect_true(all(c("design_matrices", "design_statistic") %in% getNamespaceExports("XtX")))
expect_true("design_parts" %in% getNamespaceExports("XtX"))
## the file that runs on CRAN calls every exported function (`.__` are the tables of the S4 methods, and as() calls
## coerce())
exported <- grep("^[.]__", getNamespaceExports("XtX"), value = TRUE, invert = TRUE)
expect_identical(setdiff(sub("^coerce$", "as", exported), all.names(parse("test_cran.R"))), character())

## no message names a function that is not exported, which a user cannot call (xtx#yxcr): the string constants
## of the package against its functions without the internal prefix.
ns <- asNamespace("XtX")
fns <- Filter(function(f) is.function(get(f, ns)), ls(ns))
hidden <- setdiff(
    grep("^(?!xtx_)[a-z][a-z0-9_]*$", fns, value = TRUE, perl = TRUE),
    getNamespaceExports("XtX")
)
pd <- utils::getParseData(parse(text = unlist(lapply(fns, function(f) deparse(get(f, ns)))), keep.source = TRUE))
msgs <- pd$text[pd$token == "STR_CONST"]
named <- vapply(hidden, function(h) any(grepl(paste0("\\b", h, "\\("), msgs)), NA)
expect_true(length(hidden) > 10L && length(msgs) > 1000L)
expect_identical(hidden[named], character())

same <- function(a, b, tol = 1e-9) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

## ---- plan_of() and design_parts() ----

set.seed(3)
tr <- data.frame(y = rnorm(50), x = runif(50, 1, 2), f = factor(sample(c("u", "v", "w"), 50, TRUE)))
tr$yb <- as.integer(tr$y > 0)
nd <- data.frame(x = c(1.2, 1.9, 1.5), f = factor(c("w", "u", "w"), levels = levels(tr$f)))
fo2 <- y ~ poly(x, 2) + f

## on a formula: the matrix of model.matrix() on the training terms
pf <- plan_of(fo2, tr)
expect_inherits(pf, "xtx_plan")
mf <- model.frame(pf$terms, nd, xlev = pf$xlevels)
expect_true(strict_identical(
    as.matrix(design_matrix(pf, nd)),
    model.matrix(pf$terms, mf, contrasts.arg = pf$contrasts)
))
expect_identical(plan_of(terms(fo2), tr)$xlevels, pf$xlevels)

## on lm and glm fits: the columns predict() uses
fl <- lm(fo2, tr)
parts <- design_parts(fl)
expect_true(all(c("terms", "xlevels", "contrasts") %in% names(parts)))
expect_inherits(parts$terms, "terms")
expect_identical(parts$xlevels, fl$xlevels)
pl <- plan_of(fl)
expect_inherits(pl, "xtx_plan")
expect_true(same(drop(as.matrix(design_matrix(pl, nd)) %*% coef(fl)), predict(fl, nd), 1e-12))
fg <- glm(yb ~ poly(x, 2) + f, binomial, tr)
expect_identical(design_parts(fg)$xlevels, fg$xlevels)
pg <- plan_of(fg)
expect_true(same(drop(as.matrix(design_matrix(pg, nd)) %*% coef(fg)), predict(fg, nd), 1e-12))
## the same plan as design_matrix(fit, output = "plan")
expect_true(strict_identical(
    as.matrix(design_matrix(pg, nd)),
    as.matrix(design_matrix(design_matrix(fg, output = "plan"), nd))
))

## a toy class with its own design_parts() method works with plan_of()
toy <- structure(list(formula = y ~ log(x) + f, levels = list(f = levels(tr$f))), class = "toyfit")
design_parts.toyfit <- function(model, ...) {
    list(terms = terms(model$formula), xlevels = model$levels, contrasts = list(f = "contr.sum"))
}
.S3method("design_parts", "toyfit", design_parts.toyfit)
expect_identical(design_parts(toy)$contrasts, list(f = "contr.sum"))
pt <- plan_of(toy)
expect_inherits(pt, "xtx_plan")
Xt <- as.matrix(design_matrix(pt, nd))
expect_true(same(c(Xt), c(model.matrix(~ log(x) + f, nd, contrasts.arg = list(f = "contr.sum")))))
expect_identical(colnames(Xt), c("(Intercept)", "log(x)", "f1", "f2"))
## and so does design_matrix(fit, newdata = ...)
expect_true(same(c(as.matrix(design_matrix(toy, newdata = nd))), c(Xt)))
## a method that returns something else is caught
design_parts.badfit <- function(model, ...) list(terms = "y ~ x", xlevels = NULL, contrasts = NULL)
.S3method("design_parts", "badfit", design_parts.badfit)
expect_error(plan_of(structure(list(), class = "badfit")), "terms")

## D[, j] as columns over the rows (xtx_design_columns(), behind
## design_statistic(), design_sweep() and arithmetic on a design). In
## memory the dense columns; remotely each column is the SQL of its own term
## (no term of the other columns times zero, no product by one), with the
## values of the dense matrix, also where another variable is infinite.
set.seed(6)
dc <- data.frame(
    y = rnorm(40),
    x = rnorm(40),
    z = runif(40) + 5,
    f = factor(sample(c("a", "b", "c"), 40, TRUE)),
    s = sample(c("u", "v"), 40, TRUE),
    stringsAsFactors = FALSE
)
Dm <- design_matrix(y ~ x * f + z + s, dc)
expect_identical(as.matrix(Dm[, c(3L, 1L)]), as.matrix(Dm)[, c(3L, 1L)])
expect_identical(dim(as.matrix(Dm[, 2L])), c(nrow(Dm), 1L))
Xm <- matrix(as.matrix(Dm), nrow(Dm))
expect_error(Dm[, ncol(Dm) + 1L], "out of bounds")
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    dc$id <- seq_len(nrow(dc))
    DBI::dbWriteTable(con, "dc", dc)
    Dr <- design_matrix(y ~ x * f + z + s, con, table = "dc")
    ## the values of remote columns, in the order of `id`, and the SQL that reads them
    read <- function(x, d) {
        out <- as.data.frame(x, keep = "id")
        unname(as.matrix(out[match(d$id, out$id), -1L]))
    }
    sql_of <- function(expr) {
        log <- new.env()
        old <- options(xtx.sql_log = log)
        on.exit(options(old))
        force(expr)
        paste(log$sql, collapse = "\n")
    }
    expect_equal(read(xtx_design_columns(Dr), dc), unname(Xm), tolerance = 1e-14)
    ## a subset of the columns, in the order asked, also repeated
    for (j in list(c(4L, 2L), c(4L, 4L, 2L))) {
        expect_equal(read(xtx_design_columns(Dr[, j]), dc), unname(Xm[, j]), tolerance = 1e-14)
    }
    ## the SQL of the columns of numeric variables: the variable itself (as
    ## products with unit vectors, every variable times a constant)
    Dn <- design_matrix(y ~ x + z, con, table = "dc")
    sel <- sql_of(read(xtx_design_columns(Dn[, 2:3]), dc))
    prod <- sql_of(read(Dn %*% diag(3)[, 2:3], dc))
    expect_false(grepl("* CAST('0' AS DOUBLE)", sel, fixed = TRUE))
    expect_false(grepl("* CAST('1' AS DOUBLE)", sel, fixed = TRUE))
    expect_true(grepl("* CAST('0' AS DOUBLE)", prod, fixed = TRUE))
    ## a column is finite where its own variable is: an infinite value of
    ## another variable does not reach it (a product would give NaN there)
    di <- data.frame(y = 1:4, x = c(1, Inf, 3, 4), z = c(5, 6, 7, 8), id = 1:4)
    DBI::dbWriteTable(con, "di", di)
    Di <- design_matrix(y ~ x + z, con, table = "di")
    expect_identical(read(xtx_design_columns(Di), di), unname(cbind(1, di$x, di$z)))
    ## and finite_rows(), built on it, still flags the row
    expect_identical(as.vector(as.matrix(XtX:::finite_rows(Di))) == 1, c(TRUE, FALSE, TRUE, TRUE))
    ## one-hot columns (dummies) test their level instead of reading a list
    ## or a joined table of every level: text, ENUM of the levels, ENUM of
    ## other values, logical, integer, interactions with numeric variables;
    ## Helmert columns (not one-hot) are still read off a list or a join.
    ## NULL where the factor is missing (na.pass), as the dense matrix has NA.
    set.seed(8)
    n1 <- 60
    d1 <- data.frame(
        id = seq_len(n1),
        x = rnorm(n1),
        f = sample(c("a", "b", "c", "d"), n1, TRUE),
        e = sample(c("p", "q", "r"), n1, TRUE),
        e2 = sample(c("k", "m"), n1, TRUE),
        b = sample(c(TRUE, FALSE), n1, TRUE),
        k = sample(c(2L, 5L, 9L), n1, TRUE),
        h = sample(c("u", "v", "w"), n1, TRUE),
        q = sample(sprintf("q%02d", 1:12), n1, TRUE),
        stringsAsFactors = FALSE
    )
    d1$f[c(3, 17)] <- NA
    d1$b[5] <- NA
    DBI::dbWriteTable(con, "d1", d1)
    DBI::dbExecute(con, "CREATE TYPE e_t AS ENUM ('p', 'q', 'r')")
    DBI::dbExecute(con, "CREATE TYPE e2_t AS ENUM ('z', 'm', 'k')")
    DBI::dbExecute(con, "ALTER TABLE d1 ALTER e TYPE e_t")
    DBI::dbExecute(con, "ALTER TABLE d1 ALTER e2 TYPE e2_t")
    fo1 <- ~ f + e + e2 + b + factor(k) + f:x + e:b + h + q
    d1m <- d1
    d1m$e <- factor(d1m$e, levels = c("p", "q", "r"))
    d1m$e2 <- factor(d1m$e2)
    spec1 <- design_matrix(
        fo1,
        d1m[!is.na(d1m$f) & !is.na(d1m$b), ],
        contrasts.arg = list(h = "contr.helmert", q = "contr.sum")
    )
    M1 <- as.matrix(design_matrix(spec1, d1m, na.action = na.pass))
    M1 <- matrix(M1, nrow(M1))
    D1 <- design_matrix(spec1, con, table = "d1", na.action = na.pass)
    sql1 <- sql_of(g1 <- read(xtx_design_columns(D1), d1))
    expect_equal(g1, unname(M1), tolerance = 1e-14)
    expect_identical(is.na(g1), is.na(unname(M1)))
    ## the dummies need no table of levels: only h's Helmert columns do, and the check that the 12 levels of q are known
    expect_identical(lengths(regmatches(sql1, gregexpr("LEFT JOIN (VALUES", sql1, fixed = TRUE))), 2L)
    ## q's sum-to-zero columns (two levels each of 12) test their levels
    expect_true(grepl("= 'q12' AS DOUBLE)", sql1, fixed = TRUE))
    ## a product with dense coefficients (lists and joins) agrees as well
    beta1 <- rnorm(ncol(M1))
    expect_equal(drop(read(D1 %*% beta1, d1)), drop(M1 %*% beta1), tolerance = 1e-12)
    DBI::dbDisconnect(con)
}
