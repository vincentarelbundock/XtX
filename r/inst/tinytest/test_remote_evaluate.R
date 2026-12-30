if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)

## Variables that R evaluates over remote data: the design must be that of
## model.matrix(), whatever the size of the batches.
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
DBI::dbWriteTable(con, "d", d)
DBI::dbExecute(con, "CREATE VIEW v AS SELECT * FROM d")
f <- function(v) v / length(v)
shift <- 2

same <- function(formula, table = "d", chunk_size = 7, data = d, ...) {
    M <- model.matrix(formula, data, ...)
    D <- quiet(design_matrix(formula, con, table = table, chunk_size = chunk_size, ...))
    label <- paste(deparse(formula), table, chunk_size)
    expect_identical(colnames(D), colnames(M), info = label)
    expect_equal(nrow(D), nrow(M), info = label)
    expect_equal(unname(crossprod(D)), unname(crossprod(M)), info = label)
    expect_equal(unname(as.matrix(D)), unname(M), check.attributes = FALSE, info = label)
    invisible(D)
}

## ---- functions of the whole column ----
formulas <- list(
    ~ I(x - mean(x)) + k, ~ I((x - mean(x)) / sd(x)) * g, ~ I(x > median(x)), ~ I(x / max(x)), ~ rank(x) + k,
    ~ I(cumsum(x)), ~ f(x), ~ (function(v) v - v[1])(x), ~ cut(x, 4), ~ cut(x, quantile(x), include.lowest = TRUE),
    ~ scale(x) + poly(k, 2), ~ splines::ns(x, 3), ~ I(ave(x, g)), ~ floor(x) + I(x > shift),
    ~ factor(round(x)), ~ ordered(k), ~ cbind(a = x, b = rev(x)), ~ cbind(x, rev(x)), ~ toupper(as.character(g))
)
for (fo in formulas) {
    for (size in c(7, 1000)) same(fo, chunk_size = size)
}
same(formulas[[1L]], table = "v")
same(formulas[[9L]], table = "v")

## ---- values in R are not paired with the rows by position ----
## (the rows of a view come in another order than those of the vectors)
local({
    a <- data.frame(id = c(3, 1, 2, 6, 5, 4), y = as.double(1:6), x = c(2, 7, 1, 8, 3, 9), g = c("a", "b", "a", "c", "b", "c"))
    DBI::dbWriteTable(con, "a", a)
    DBI::dbExecute(con, "CREATE VIEW av AS SELECT * FROM a ORDER BY id")
    w <- a$y
    two <- c(1, 2)
    one <- 3
    breaks <- c(0, 2, 4, 6, 8, 10, 12)
    six <- breaks[-7]
    tab <- c(a = 1, b = 2, c = 3, d = 4, e = 5, f = 6)
    look <- data.frame(g = names(tab), v = unname(tab))
    fit <- stats::lm(y ~ x, a)
    mult <- function(u, v) u * v
    x <- rev(a$x) # (the column hides it)
    D <- design_matrix(~y, con, table = "av")
    tables <- DBI::dbListTables(con)
    order <- "Remote rows have no order"
    for (e in expression(
        y * w, y * a$y, y * a[["y"]], ifelse(w > 3, y, 0), pmin(y, w), y + rev(w), y * two, y * c(1, 2), y * (w + x),
        sum(y * w), mult(y, w), weighted.mean(y, w), y[w > 3], w %in% y, cbind(y, w)[, 2], y * fitted(fit), fit$model$y - y
    )) {
        expect_error(eval(bquote(with(D, .(e)))), order, info = deparse(e))
    }
    expect_error(with(D, y * a$y), "the 6 values of `a$y` in R cannot be paired with them: store them in a column", fixed = TRUE)
    for (fo in list(~ I(y * w), ~ y + w, ~ I(y * two), ~ poly(x, 2):w, ~ factor(paste(g, w)), ~ mult(y, w))) {
        expect_error(design_matrix(fo, con, table = "av"), order, info = deparse(fo))
    }
    expect_error(design_matrix(design_matrix(~ I(y * w), a), con, table = "av"), order)
    expect_error(design_matrices(y * w ~ x, con, table = "av"), order)
    expect_error(design_matrices(cbind(round(y + w), round(y)) ~ x, con, table = "av"), order)
    expect_error(design_matrices(cbind(round(y), round(y + w)) ~ x, con, table = "av"), order)
    expect_error(design_matrices(y ~ x + offset(round(x + w)) + offset(round(x)), con, table = "av"), order)
    expect_error(design_matrices(y ~ x + offset(x * w), con, table = "av"), order)
    expect_error(design_matrices(y ~ x, con, weights = w * x, table = "av"), order)
    expect_error(design_matrices(y ~ x, con, offset = w + x, table = "av"), order)
    expect_error(design_matrices(y ~ x, con, subset = w > 3, table = "av"), order)
    ## (nothing was read into a table; those of earlier designs can go at any time)
    expect_identical(setdiff(DBI::dbListTables(con), tables), character())

    ## constants, lookups and parameters are not paired, even when they have
    ## as many values as the table has rows
    for (e in expression(
        y %in% w, y * one, y * sum(w), y * w[1], tab[g], unname(tab[g]) * y, match(g, names(tab)), look$v[match(g, look$g)],
        findInterval(x, six), as.numeric(cut(x, breaks)), as.numeric(factor(g, levels = names(tab))), mult(y, two[2]),
        sapply(y, function(u) sum(u * w)), predict(fit, data.frame(x = x)), drop(cbind(x, y) %*% two),
        rowSums(sapply(two, function(k) x > k)), y * w[[2]] + sum(sapply(w, function(y) y + 1))
    )) {
        r <- quiet(eval(bquote(with(D, .(e)))))
        r <- sort(as.double(as.data.frame(r)[[1L]]))
        expect_equal(r, sort(as.double(unname(eval(e, a)))), info = deparse(e))
    }
    quantiles <- c(2, 3, 5, 6, 7, 8)
    sorted <- a[base::order(a$id), ]
    for (fo in list(
        ~ cut(x, breaks = breaks), ~ factor(g, levels = names(tab)[1:3]), ~ poly(x, 2), ~ splines::ns(x, knots = quantiles),
        ~ splines::bs(x, 3, Boundary.knots = c(0, 20)), ~ I(tab[g]), ~ I(y %in% w)
    )) {
        expect_equal(
            unname(crossprod(quiet(design_matrix(fo, con, table = "av")))),
            unname(crossprod(model.matrix(fo, sorted))),
            info = deparse(fo)
        )
    }
    ## (as many new rows as the spline has boundary knots)
    DBI::dbExecute(con, "CREATE TABLE a2 AS SELECT * FROM a WHERE id < 3")
    spec <- design_matrix(~ splines::ns(x, knots = two + 2), a)
    expect_equal(crossprod(quiet(design_matrix(spec, con, table = "a2"))), crossprod(design_matrix(spec, a[a$id < 3, ])))
    ## the draw of an expression is that of R
    set.seed(5)
    r <- quiet(as.data.frame(with(D, y * stats::runif(1)))[[1L]])
    set.seed(5)
    expect_equal(sort(r), a$y * stats::runif(1))
})

## Which expressions are evaluated in batches: only functions of base R known
## to work element by element, on columns and single constants.
batches <- function(e, env = globalenv()) XtX:::xtx_rowwise(e, c(x = "double", k = "integer", day = "other"), env)
local({
    shift <- 2
    pair <- c(1, 2)
    e <- environment()
    expect_true(batches(quote(I(floor(x) %% shift > -1)), e))
    expect_true(batches(quote(round(log(x, 3), digits = 2)), e))
    expect_true(batches(quote(poly(x, 2, coefs = list(alpha = 1, norm2 = 1))), e))
    expect_true(batches(quote(scale(x, center = 1, scale = FALSE)), e))
    for (ex in expression(
        mean(x), rank(x), x - mean(x), x + pair, x + c(1, 2), poly(x, 2), scale(x), scale(x, center = 1),
        splines::ns(x, 3), f(x), (function(v) v)(x), ifelse(x > 1, "a", 0), day > 3, factor(x), missing_name + x
    )) {
        expect_false(batches(ex, e), info = deparse(ex))
    }
    floor <- function(x) x - mean(x)
    expect_false(batches(quote(floor(x)), environment()))
})

## Other data scored by a design: its functions see all the new rows, and the
## parameters of poly() and scale() are those of the first data.
new <- transform(d[1:40, ], x = x * 2 + 1)
DBI::dbWriteTable(con, "new", new)
for (fo in list(~ I(x - mean(x)) + scale(x), ~ poly(x, 2) * g, ~ C(t, contr.sum), ~ cut(x, c(-10, 5, 7, 100)))) {
    M <- suppressWarnings(design_matrix(design_matrix(fo, d), new))
    D <- quiet(design_matrix(fo, con, table = "d", chunk_size = 7))
    S <- suppressWarnings(quiet(design_matrix(D, con, table = "new", chunk_size = 7)))
    expect_equal(crossprod(S), crossprod(M), info = deparse(fo))
    expect_equal(as.matrix(suppressWarnings(design_matrix(D, new))), as.matrix(M), check.attributes = FALSE)
}

## The columns of a fit: evaluated on every row, before `subset`, as lm() does.
m <- quiet(design_matrices(y ~ I(x - mean(x)) + factor(round(x)), con, table = "d", subset = k > 2))
mf <- lm(y ~ I(x - mean(x)) + factor(round(x)), d, subset = k > 2)
expect_equal(unname(crossprod(m$x)), unname(crossprod(model.matrix(mf))))

## ---- contrasts of the formula ----
for (fo in list(
    ~ C(g, contr.sum), ~ C(g, sum), ~ C(g, base = 2) + x, ~ C(t, contr.helmert), ~ C(g, contr.poly, 2) + k,
    ~ C(factor(k), contr.treatment(5, base = 3)) * x, ~ 0 + C(t, contr.sum)
)) {
    expect_silent(quiet(design_matrix(fo, con, table = "d")), info = deparse(fo))
    same(fo)
}
same(~ C(t, contr.sum), contrasts.arg = list(`C(t, contr.sum)` = "contr.treatment"))

## ---- missing values ----
for (fo in list(
    ~ ifelse(is.na(z), 0, z), ~ is.na(z) + x, ~ I(l %in% TRUE), ~ factor(ifelse(is.na(t), "none", t)),
    ~ is.finite(z) + z, ~ I(z - mean(z, na.rm = TRUE)), ~ x + I(z^2 + floor(z))
)) {
    same(fo)
}
expect_error(quiet(design_matrix(~ addNA(t), con, table = "d")), "has a level for missing values")
expect_error(same(~ I(z - mean(z)), data = transform(d, z = 0)), "no complete rows")
## poly() fails on missing values: it is evaluated on the others.
D <- quiet(design_matrix(~ poly(z, 2), con, table = "d", chunk_size = 7))
expect_equal(unname(crossprod(D)), unname(crossprod(model.matrix(~ poly(z, 2), d[!is.na(d$z), ]))))

## ---- unused levels ----
for (fo in list(~ g, ~ factor(g), ~ as.factor(g), ~ as.character(g), ~ factor(g) * x, ~ factor(g) + poly(x, 2))) same(fo)

## Levels that occur only outside `subset`, or where another variable is
## missing, are no levels of a fit: of an ENUM, of whole numbers that SQL
## groups, and beside a variable that R evaluates.
DBI::dbExecute(con, "CREATE VIEW years AS SELECT *, k::BIGINT + 2000 AS year FROM d")
dy <- transform(d, year = k + 2000)
for (fo in list(
    y ~ factor(year), y ~ factor(year) + I(x - mean(x)), y ~ factor(g) + factor(round(x)), y ~ g + poly(x, 2) + factor(year)
)) {
    m <- quiet(design_matrices(fo, con, table = "years", subset = k > 2 & g != "b"))
    M <- model.matrix(lm(fo, dy, subset = k > 2 & g != "b"))
    expect_identical(colnames(m$x), colnames(M), info = deparse(fo))
    expect_equal(unname(crossprod(m$x)), unname(crossprod(M)), info = deparse(fo))
    expect_equal(sum(m$x %*% rep(1, ncol(M))), sum(M), info = deparse(fo))
}

## A misspelt variable inside a call that R evaluates.
expect_error(quiet(design_matrix(~ log(gendre) + x, con, table = "d")), "^object 'gendre' not found$")
expect_error(quiet(design_matrix(~ poly(gendre, 2), con, table = "d")), "^object 'gendre' not found$")

## A misspelt name given for a column.
D <- design_matrix(~x, con, table = "d")
expect_error(crossprod(D, "yy"), "no column `yy` in the remote data")
expect_error(crossprod(D, weights = "yy"), "no column `yy` in the remote data")
expect_error(design_statistic(D, "sum", by = "yy"), "no column `yy` in the remote data")

## ---- the copies of the source ----
## Only the columns that an expression uses go through R: the others keep
## their type and values, such as integers that a double cannot hold.
DBI::dbExecute(con, "CREATE TABLE ids AS SELECT i::DOUBLE AS x, 9007199254740993 + i AS id, [i, 1] AS l FROM range(20) t(i)")
D <- quiet(design_matrix(~ I(x - median(x)), con, table = "ids"))
got <- DBI::dbGetQuery(con, sprintf("SELECT COUNT(DISTINCT id)::INTEGER AS n, ANY_VALUE(typeof(id)) AS type FROM (%s)", D$src$select))
expect_identical(got$n, 20L)
expect_identical(got$type, "BIGINT")
## They are dropped once no design or column reads them.
rm(S, m)
copies <- function() DBI::dbGetQuery(con, "SELECT table_name FROM duckdb_tables() WHERE temporary")$table_name
for (i in 1:3) {
    D <- quiet(design_matrix(~ I(x - median(x)) + k, con, table = "v"))
    r <- quiet(with(D, rank(x)))
}
total <- sum(r)
rm(D)
invisible(gc())
D <- design_matrix(~ x, con, table = "d")
expect_equal(nrow(D), n)
expect_identical(length(copies()), 1L)
expect_equal(sum(r), total)
rm(r)
invisible(gc())
D <- design_matrix(~ k, con, table = "d")
expect_equal(nrow(D), n)
expect_identical(copies(), character())

DBI::dbDisconnect(con, shutdown = TRUE)

## A failure of the core is an error, never a reason to evaluate in R.
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "d", data.frame(x = c(1, 2, 4)))
    D <- design_matrix(~ x, con, table = "d")
    broken <- function(x) XtX:::xtx_sql_fn("nosuch", "s.x")
    plain <- function(x) stop("not for a column")
    err <- tryCatch(with(D, broken(x)), error = function(e) e)
    expect_inherits(err, "xtx_core_error")
    expect_true(grepl("unknown statement 'fn'", conditionMessage(err)))
    twice <- function(x) if (inherits(x, "xtx_column")) plain(x) else 2 * x
    expect_equal(sort(as.numeric(as.data.frame(suppressMessages(with(D, twice(x))))[[1L]])), c(2, 4, 8))
})
