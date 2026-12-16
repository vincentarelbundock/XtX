## The exported layer for package developers: design_parts(), plan_of()
## and design_patterns(). Only exported functions are called here (and base
## R / stats), in memory and on a DuckDB table.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

expect_true(all(c("design_matrices", "design_statistic") %in% getNamespaceExports("XtX")))
expect_false(any(c("design_parts", "design_patterns") %in% getNamespaceExports("XtX")))

## no message names a function that is not exported, which a user cannot call (xtx#yxcr): the string constants
## of the package against its functions without the internal prefix. (design_parts() is the generic that a
## method is written for.)
ns <- asNamespace("XtX")
fns <- Filter(function(f) is.function(get(f, ns)), ls(ns))
hidden <- setdiff(
    grep("^(?!xtx_)[a-z][a-z0-9_]*$", fns, value = TRUE, perl = TRUE),
    c(getNamespaceExports("XtX"), "design_parts")
)
pd <- utils::getParseData(parse(text = unlist(lapply(fns, function(f) deparse(get(f, ns)))), keep.source = TRUE))
msgs <- pd$text[pd$token == "STR_CONST"]
named <- vapply(hidden, function(h) any(grepl(paste0("\\b", h, "\\("), msgs)), NA)
expect_true(length(hidden) > 20L && length(msgs) > 1000L)
expect_identical(hidden[named], character())

same <- function(a, b, tol = 1e-9) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

## ---- design_patterns() ----

set.seed(17)
n <- 600
d <- data.frame(
    f = sample(c("a", "b", "c"), n, TRUE),
    x = sample(0:4, n, TRUE) / 2,
    g = sample(1:3, n, TRUE),
    w = sample(c(0.5, 1, 2), n, TRUE),
    xc = rnorm(n)
)
d$y <- d$x + match(d$f, c("a", "b", "c")) + rnorm(n)
fo <- y ~ f * x

## The patterns as plain matrices, sorted by the rows of the design and the
## keys (the order of the patterns is not part of the contract).
sorted <- function(p) {
    X <- as.matrix(p$x)
    X <- matrix(as.double(X), nrow(X))
    K <- if (!is.null(p$keys)) matrix(as.double(p$keys), nrow(p$keys))
    M <- cbind(X, K)
    o <- do.call(order, unname(as.data.frame(M)))
    list(
        x = X[o, , drop = FALSE],
        z = p$z[o],
        w = p$w[o],
        within = p$within,
        rows = p$rows,
        keys = if (!is.null(K)) K[o, , drop = FALSE]
    )
}

## The reference in base R: group the rows of model.matrix() (and keys).
reference <- function(X, z, w = NULL, K = NULL) {
    if (is.null(w)) {
        w <- rep(1, length(z))
    }
    M <- cbind(unname(X), K)
    key <- do.call(paste, c(lapply(seq_len(ncol(M)), function(j) sprintf("%a", as.double(M[, j]))), sep = "\r"))
    idx <- match(key, unique(key))
    sw <- drop(rowsum(w, idx, reorder = TRUE))
    m <- drop(rowsum(w * z, idx, reorder = TRUE)) / sw
    pos <- w > 0
    within <- sum(w[pos] * (z[pos] - m[idx[pos]])^2)
    keep <- sw > 0
    U <- M[!duplicated(key), , drop = FALSE][keep, , drop = FALSE]
    p <- list(
        x = U[, seq_len(ncol(X)), drop = FALSE],
        z = m[keep],
        w = sw[keep],
        within = within,
        rows = length(z),
        keys = if (!is.null(K)) U[, -seq_len(ncol(X)), drop = FALSE]
    )
    sorted(p)
}

same_patterns <- function(a, b, tol = 1e-9) {
    same(a$x, b$x, tol) &&
        same(a$z, b$z, tol) &&
        same(a$w, b$w, tol) &&
        same(a$within, b$within, tol) &&
        same(a$rows, b$rows) &&
        (is.null(a$keys) && is.null(b$keys) || same(a$keys, b$keys, tol))
}

D <- design_matrix(fo, d)
X <- model.matrix(fo, d)

## the public list
p <- design_patterns(D, d$y, compress = TRUE)
expect_identical(names(p), c("x", "z", "w", "within", "rows", "keys"))
expect_inherits(p$x, "xtx_matrix")
expect_identical(colnames(as.matrix(p$x)), colnames(X))
expect_true(nrow(p$x) < n)
expect_true(is.double(p$w) && length(p$w) == nrow(p$x))
expect_null(p$keys)
expect_equal(sum(p$w), n)
expect_equal(p$rows, n)
expect_true(same_patterns(sorted(p), reference(X, d$y)))

## weighted, and with keys
pw <- design_patterns(D, d$y, d$w, compress = TRUE)
expect_true(same_patterns(sorted(pw), reference(X, d$y, d$w)))
pk <- design_patterns(D, d$y, d$w, keys = cbind(g = d$g), compress = TRUE)
expect_identical(colnames(pk$keys), "g")
expect_true(same_patterns(sorted(pk), reference(X, d$y, d$w, cbind(d$g))))
expect_true(nrow(pk$x) > nrow(pw$x))

## zero weights: the rows do not enter the statistics
w0 <- d$w
w0[d$f == "a" & d$x == 0] <- 0
p0 <- design_patterns(D, d$y, w0, compress = TRUE)
expect_true(all(p0$w > 0))
expect_true(same_patterns(sorted(p0), reference(X, d$y, w0)))

## lm on the patterns, with their weights, is lm on the rows
l <- lm(fo, d)
lp <- lm(p$z ~ as.matrix(p$x) - 1, weights = p$w)
expect_true(same(coef(lp), coef(l)))
expect_true(same(sum(weights(lp) * residuals(lp)^2) + p$within, sum(residuals(l)^2)))
lw <- lm(fo, d, weights = w)
lpw <- lm(pw$z ~ as.matrix(pw$x) - 1, weights = pw$w)
expect_true(same(coef(lpw), coef(lw)))
expect_true(same(sum(weights(lpw) * residuals(lpw)^2) + pw$within, sum(weights(lw) * residuals(lw)^2)))

## when compression does not apply: NULL
expect_null(design_patterns(D, d$y, compress = FALSE))
Dc <- design_matrix(y ~ xc, d)
expect_null(design_patterns(Dc, d$y, compress = TRUE))

## errors
expect_error(design_patterns(as.matrix(D), d$y), "design")
expect_error(design_patterns(D, d$y, compress = "yes"), "compress")
expect_error(design_patterns(D, d$y[-1]), "one value per row")
yna <- d$y
yna[3] <- NA
expect_error(design_patterns(D, yna, compress = TRUE), "missing or infinite")
wneg <- d$w
wneg[2] <- -1
expect_error(design_patterns(D, d$y, wneg, compress = TRUE), "non-negative")

## the same patterns and statistics on a DuckDB table
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    d$yna <- yna
    d$wneg <- wneg
    d$w0 <- w0
    DBI::dbWriteTable(con, "d2", d)
    R <- suppressMessages(design_matrix(fo, con, table = "d"))
    R2 <- suppressMessages(design_matrix(fo, con, table = "d2"))

    pr <- design_patterns(R, "y", compress = TRUE)
    expect_identical(names(pr), names(p))
    expect_inherits(pr$x, "xtx_matrix")
    expect_identical(colnames(as.matrix(pr$x)), colnames(X))
    expect_true(same_patterns(sorted(pr), sorted(p)))

    prw <- design_patterns(R, "y", "w", compress = TRUE)
    expect_true(same_patterns(sorted(prw), sorted(pw)))
    prk <- design_patterns(R, "y", "w", keys = "g", compress = TRUE)
    expect_identical(colnames(prk$keys), "g")
    expect_true(same_patterns(sorted(prk), sorted(pk)))
    pr0 <- design_patterns(R2, "y", "w0", compress = TRUE)
    expect_true(same_patterns(sorted(pr0), sorted(p0)))

    ## SQL expressions, as in memory
    prs <- design_patterns(R, DBI::SQL("2 * y"), DBI::SQL("w + 1"), keys = DBI::SQL("g + 1"), compress = TRUE)
    pms <- design_patterns(D, 2 * d$y, d$w + 1, keys = d$g + 1, compress = TRUE)
    expect_true(same_patterns(sorted(prs), sorted(pms)))

    ## design_column()s of the design, and products with it, as in memory
    b <- coef(lm(fo, d))
    prc <- design_patterns(
        R,
        design_column(R, "y") - R %*% b,
        2 * design_column(R, "w"),
        keys = design_column(R, "g"),
        compress = TRUE
    )
    pmc <- design_patterns(D, d$y - D %*% b, 2 * d$w, keys = d$g, compress = TRUE)
    expect_true(same_patterns(sorted(prc), sorted(pmc)))
    expect_true(same_patterns(sorted(pmc), reference(X, d$y - drop(X %*% b), 2 * d$w, cbind(d$g))))

    ## lm on the remote patterns is lm on the rows
    lpr <- lm(prw$z ~ as.matrix(prw$x) - 1, weights = prw$w)
    expect_true(same(coef(lpr), coef(lw)))

    ## NULL and errors, as in memory
    expect_null(design_patterns(R, "y", compress = FALSE))
    Rc <- suppressMessages(design_matrix(y ~ xc, con, table = "d"))
    expect_null(design_patterns(Rc, "y", compress = TRUE))
    expect_error(design_patterns(R, "nope", compress = TRUE), "no column")
    expect_error(design_patterns(R2, "yna", compress = TRUE), "missing or infinite")
    expect_error(design_patterns(R2, "y", "wneg", compress = TRUE), "non-negative")
    expect_error(design_patterns(R, "f", compress = TRUE), "not numeric")
    test_con_done(con)
}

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

## design_relation(): the rows of a remote design and columns over them as
## what a query reads (connection, source, filter, expressions)
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    set.seed(5)
    dr <- data.frame(y = rnorm(30), x = rnorm(30), id = rep(1:6, 5), g = rep(c("a", "b", "c"), 10))
    dr$x[4] <- NA
    DBI::dbWriteTable(con, "dr", dr)
    D <- design_matrix(~x, con, table = "dr")
    r <- design_relation(D, list(xb = D %*% c(1, 2), key = design_key(D, c("id", "g"))))
    expect_identical(names(r$sql), c("xb", "key"))
    expect_identical(lengths(r$sql), c(xb = 1L, key = 2L))
    got <- DBI::dbGetQuery(
        r$con,
        sprintf(
            "SELECT %s AS id, SUM(%s) AS s FROM (%s) AS s WHERE %s GROUP BY 1 ORDER BY 1",
            r$sql$key[1L],
            r$sql$xb,
            r$select,
            r$filter
        )
    )
    ok <- !is.na(dr$x)
    expect_equal(got$s, as.vector(tapply(1 + 2 * dr$x[ok], dr$id[ok], sum)), tolerance = 1e-12)
    expect_error(design_relation(D, list(a = 1)), "must be a column")
    expect_error(design_relation(design_matrix(~x, dr), list(a = 1)))
    DBI::dbDisconnect(con)
}

## design_columns(): the columns of a design as columns over its rows. In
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
expect_identical(design_columns(Dm), as.matrix(Dm)[, seq_len(ncol(Dm)), drop = FALSE])
expect_identical(design_columns(Dm, c(3L, 1L)), as.matrix(Dm)[, c(3L, 1L)])
expect_identical(dim(design_columns(Dm, 2L)), c(nrow(Dm), 1L))
Xm <- matrix(as.matrix(Dm), nrow(Dm))
expect_error(design_columns(Dm, 0L))
expect_error(design_columns(Dm, ncol(Dm) + 1L))
expect_error(design_columns(Xm))
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    dc$id <- seq_len(nrow(dc))
    DBI::dbWriteTable(con, "dc", dc)
    Dr <- design_matrix(y ~ x * f + z + s, con, table = "dc")
    cols <- design_columns(Dr)
    r <- design_relation(Dr, list(x = cols, id = design_key(Dr, "id")))
    expect_identical(length(r$sql$x), ncol(Dm))
    got <- DBI::dbGetQuery(
        r$con,
        sprintf(
            "SELECT %s AS id, %s FROM (%s) AS s WHERE %s ORDER BY 1",
            r$sql$id,
            paste(sprintf("%s AS c%d", r$sql$x, seq_along(r$sql$x)), collapse = ", "),
            r$select,
            r$filter
        )
    )
    expect_equal(unname(as.matrix(got[-1L])), unname(Xm), tolerance = 1e-14)
    ## a subset of the columns, in the order asked
    r2 <- design_relation(Dr, list(x = design_columns(Dr, c(4L, 2L)), id = design_key(Dr, "id")))
    got2 <- DBI::dbGetQuery(
        r2$con,
        sprintf(
            "SELECT %s AS id, %s AS a, %s AS b FROM (%s) AS s WHERE %s ORDER BY 1",
            r2$sql$id,
            r2$sql$x[1L],
            r2$sql$x[2L],
            r2$select,
            r2$filter
        )
    )
    expect_equal(unname(as.matrix(got2[-1L])), unname(Xm[, c(4L, 2L)]), tolerance = 1e-14)
    ## Repeated remote columns retain the requested order.
    r3 <- design_relation(Dr, list(x = design_columns(Dr, c(4L, 4L, 2L)), id = design_key(Dr, "id")))
    got3 <- DBI::dbGetQuery(
        r3$con,
        sprintf(
            "SELECT %s AS id, %s AS a, %s AS b, %s AS c FROM (%s) AS s WHERE %s ORDER BY 1",
            r3$sql$id,
            r3$sql$x[1L],
            r3$sql$x[2L],
            r3$sql$x[3L],
            r3$select,
            r3$filter
        )
    )
    expect_equal(unname(as.matrix(got3[-1L])), unname(Xm[, c(4L, 4L, 2L)]), tolerance = 1e-14)
    ## the SQL of the columns of numeric variables: the variable itself (as
    ## products with unit vectors, every variable times a constant)
    Dn <- design_matrix(y ~ x + z, con, table = "dc")
    sel <- design_relation(Dn, list(x = design_columns(Dn, 2:3)))$select
    prod <- design_relation(Dn, list(x = Dn %*% diag(3)[, 2:3]))$select
    expect_false(grepl("* CAST('0' AS DOUBLE)", sel, fixed = TRUE))
    expect_false(grepl("* CAST('1' AS DOUBLE)", sel, fixed = TRUE))
    expect_true(grepl("* CAST('0' AS DOUBLE)", prod, fixed = TRUE))
    ## a column is finite where its own variable is: an infinite value of
    ## another variable does not reach it (a product would give NaN there)
    di <- data.frame(y = 1:4, x = c(1, Inf, 3, 4), z = c(5, 6, 7, 8), id = 1:4)
    DBI::dbWriteTable(con, "di", di)
    Di <- design_matrix(y ~ x + z, con, table = "di")
    ri <- design_relation(Di, list(x = design_columns(Di), id = design_key(Di, "id")))
    gi <- DBI::dbGetQuery(
        ri$con,
        sprintf(
            "SELECT %s AS id, %s FROM (%s) AS s WHERE %s ORDER BY 1",
            ri$sql$id,
            paste(sprintf("%s AS c%d", ri$sql$x, 1:3), collapse = ", "),
            ri$select,
            ri$filter
        )
    )
    expect_identical(unname(as.matrix(gi[-1L])), unname(cbind(1, di$x, di$z)))
    ## and finite_rows(), built on it, still flags the row
    expect_identical(as.vector(XtX:::finite_rows(Di)) == 1, c(TRUE, FALSE, TRUE, TRUE))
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
    r1 <- design_relation(D1, list(x = design_columns(D1), id = design_key(D1, "id")))
    g1 <- DBI::dbGetQuery(
        r1$con,
        sprintf(
            "SELECT %s AS id, %s FROM (%s) AS s WHERE %s ORDER BY 1",
            r1$sql$id,
            paste(sprintf("%s AS c%d", r1$sql$x, seq_len(ncol(M1))), collapse = ", "),
            r1$select,
            r1$filter
        )
    )
    expect_equal(unname(as.matrix(g1[-1L])), unname(M1), tolerance = 1e-14)
    expect_identical(is.na(unname(as.matrix(g1[-1L]))), is.na(unname(M1)))
    ## the dummies need no table of levels: only h's Helmert columns do
    expect_identical(lengths(regmatches(r1$select, gregexpr("LEFT JOIN (VALUES", r1$select, fixed = TRUE))), 1L)
    ## q's sum-to-zero columns (two levels each of 12) test their levels
    expect_true(grepl("= 'q12' AS DOUBLE)", r1$select, fixed = TRUE))
    ## a product with dense coefficients (lists and joins) agrees as well
    beta1 <- rnorm(ncol(M1))
    rp <- design_relation(D1, list(x = D1 %*% beta1, id = design_key(D1, "id")))
    gp <- DBI::dbGetQuery(
        rp$con,
        sprintf(
            "SELECT %s AS id, %s AS p FROM (%s) AS s WHERE %s ORDER BY 1",
            rp$sql$id,
            rp$sql$x,
            rp$select,
            rp$filter
        )
    )
    expect_equal(gp$p, drop(M1 %*% beta1), tolerance = 1e-12)
    DBI::dbDisconnect(con)
}
