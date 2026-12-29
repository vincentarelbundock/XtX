## The SQL generator of the C core (core/sql.c, Kata m6nd): identifier quoting
## as the driver does it, the byte order of products, the plan of a scan, and
## the generator's own requests (xtx_sql_request(): what Python calls)
## against the statements of the golden corpus.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")
con <- test_con()

## quoting: the same as DBI's on plain words, odd names and every keyword in every case
words <- con@reserved_words
x <- c(
    "a",
    "A",
    "a b",
    "group",
    "Group",
    "SELECT",
    "_x",
    "1a",
    "x1",
    "é",
    "a\"b",
    "__xtx_v1",
    "order",
    "type",
    "left",
    "default",
    "year",
    "name",
    "a.b",
    "",
    "x y\"z",
    toupper(words),
    tools::toTitleCase(words),
    words
)
D0 <- list(src = list(holder = list2env(list(con = con))))
expect_identical(XtX:::xtx_qi(D0, x), as.character(DBI::dbQuoteIdentifier(con, x)))
## the table compiled in does the same (on this DuckDB)
q0 <- .Call(XtX:::C_xtx_c_sql_quote, NULL, enc2utf8(x))
expect_identical(q0, as.character(DBI::dbQuoteIdentifier(con, x)))

## products: columns in byte order, whatever the locale; responses and weights after them
expect_identical(
    XtX:::xtx_sql_prod(c("__xtx_v3_1", "__xtx_v21", "__xtx_v2_1", "__xtx_v3"), NULL, "__xtx_y1"),
    "__xtx_v21 * __xtx_v2_1 * __xtx_v3 * __xtx_v3_1 * __xtx_y1"
)
expect_identical(XtX:::xtx_sql_prod(character()), "CAST(1 AS DOUBLE)")
expect_identical(XtX:::xtx_sql_prod(character(), "__xtx_w"), "__xtx_w")
expect_identical(XtX:::xtx_sql_prod(character(), "__xtx_wy", "y"), "y * __xtx_wy")
## weighted, two factors or more: a b w, unless a b overflows or underflows on finite nonzero factors: then 0
## for a zero weight, (w a) b for one that is not finite, otherwise w a b in range, each scaled by a power of 2
## near 1 (as in memory)
h <- function(v) sprintf("round(log2(abs(%s)) / 2)", v)
sc <- function(v) sprintf("(%s * pow(2, -%s) * pow(2, -%s))", v, h(v), h(v))
H <- paste(h("__xtx_w"), "+", h("b"), "+", h("a"))
expect_identical(
    XtX:::xtx_sql_prod("b", "__xtx_w", "a"),
    paste(
        "CASE WHEN isfinite(b * a) AND abs(b * a) >= CAST('2.2250738585072014e-308' AS DOUBLE) THEN b * a * __xtx_w",
        "WHEN NOT (isfinite(b) AND isfinite(a)) THEN b * a * __xtx_w",
        "WHEN b = 0 OR a = 0 THEN b * a * __xtx_w WHEN __xtx_w = 0 THEN CAST(0 AS DOUBLE)",
        "WHEN NOT isfinite(__xtx_w) THEN (__xtx_w * b) * a ELSE",
        sc("__xtx_w"),
        "*",
        sc("b"),
        "*",
        sc("a"),
        sprintf("* pow(2, %s) * pow(2, %s) END", H, H)
    )
)
## the operands are the columns of the design (the first n1 columns, then the others): a column of two factors
## or more is their product, as in memory, so that a column that is not finite, or rounded to 0, stays so
expect_true(startsWith(
    XtX:::xtx_sql_prod(c("x", "u", "x", "u"), "__xtx_w", n1 = 2L),
    paste(
        "CASE WHEN isfinite((u * x) * (u * x)) AND abs((u * x) * (u * x)) >= CAST('2.2250738585072014e-308' AS DOUBLE)",
        "THEN (u * x) * (u * x) * __xtx_w WHEN NOT (isfinite((u * x))) THEN (u * x) * (u * x) * __xtx_w",
        "WHEN (u * x) = 0 THEN"
    )
))
expect_true(startsWith(
    XtX:::xtx_sql_prod(c("v", "u", "x"), "__xtx_w", "y", n1 = 1L),
    "CASE WHEN isfinite((u * x) * v * y) AND"
))
## one operand: the plain product
expect_identical(XtX:::xtx_sql_prod(c("x", "u"), "__xtx_w", n1 = 2L), "u * x * __xtx_w")
expect_identical(
    XtX:::xtx_sql_vnames(c(2L, 3L, 3L), c(1L, 2L, 2L), c(1L, 1L, 2L)),
    c("__xtx_v2", "__xtx_v3_1", "__xtx_v3_2")
)

## the plan of a scan (a core of its own, without a design): a set within another is summed within
## the larger one; one statement with GROUPING SETS; the owner is the smallest set that has the factors
scan <- function(items, cells = c(3L, 4L, 5L, 2L), by = character(), limit = NA_real_, n = 100) {
    U <- lapply(items, function(i) as.integer(i[[1L]]))
    e <- vapply(items, function(i) i[[2L]], "")
    .Call(XtX:::C_xtx_c_sql_scan, "SELECT 1", cells, by, limit, n, U, e, rep(TRUE, length(e)))
}
p <- scan(list(list(c(1, 2), "x"), list(1, "x"), list(3, "y")))
expect_equal(length(p$sql), 1L)
expect_identical(
    p$sql,
    paste0(
        "WITH b AS (SELECT 1) SELECT __xtx_c1, __xtx_c2, __xtx_c3, ",
        "CAST(GROUPING(__xtx_c1, __xtx_c2, __xtx_c3) AS INTEGER) AS __xtx_gs, ",
        "COALESCE(SUM(x), 0) AS __xtx_m1, COALESCE(SUM(y), 0) AS __xtx_m2 FROM b GROUP BY GROUPING SETS ((__xtx_c1, __xtx_c2), (__xtx_c3))"
    )
)
expect_identical(p$masks[[1L]], c(1L, 6L))
expect_identical(unname(p$items[, 2L]), c(1L, 1L, 2L)) # columns
expect_identical(unname(p$items[, 3L]), c(1L, 1L, 2L)) # owners: item 2 (factor 1) sits in the set (1, 2)
## no items, and sums over the whole table (no key: no GROUP BY; 0 over no rows)
expect_identical(scan(list())$sql, character())
expect_identical(
    scan(list(list(integer(), "1")))$sql,
    "WITH b AS (SELECT 1) SELECT COALESCE(SUM(1), 0) AS __xtx_m1 FROM b"
)
## too many cells for one statement: one per set
big <- scan(list(list(1, "x"), list(2, "x"), list(1, "z")), cells = c(3000L, 3000L, 2L))
expect_equal(length(big$sql), 1L)
big <- scan(list(list(c(1, 2), "x"), list(c(2, 3), "x")), cells = c(4000L, 4000L, 4000L))
expect_equal(length(big$sql), 2L)
expect_identical(unname(big$items[, 1L]), c(0L, 1L))
## the trial of compressed products: LIMIT, and only the one set
tr <- scan(list(list(1, "x")), by = "__xtx_v2", limit = 1e6, n = 50)
expect_true(grepl(
    "MATERIALIZED (SELECT __xtx_v2, __xtx_c1, COALESCE(SUM(x), 0) AS __xtx_m1 FROM b GROUP BY ALL LIMIT 50)",
    tr$sql,
    fixed = TRUE
))
expect_true(grepl("<= 49$", tr$sql))

## the generator's own requests give the statements the golden corpus recorded
dir <- system.file("remote-golden", package = "XtX")
if (!nzchar(dir)) {
    dir <- file.path("..", "remote-golden")
}
if (!file.exists(file.path(dir, "statements.txt"))) {
    exit_file("remote golden corpus not found")
}
source(file.path(dir, "cases.R"))
lines <- readLines(file.path(dir, "statements.txt"))
scans <- list()
i <- 1L
while (i <= length(lines)) {
    h <- strsplit(lines[i], " ")[[1L]]
    k <- as.integer(h[4L])
    if (h[3L] == "scan") {
        scans[[h[2L]]] <- lines[i + seq_len(k)]
    }
    i <- i + k + 1L
}
golden_table(con, dir)
for (case in golden_cases) {
    r <- golden_run(case, con)
    D2 <- XtX:::xtx_remote_from_spec(r$spec, con)
    q <- r$request
    first <- XtX:::xtx_sql_request(D2, q$op, q)
    want <- scans[[case$name]]
    expect_identical(first$sql, want[seq_along(first$sql)], info = case$name)
    ## (a trial that gives up is followed by the plain scan)
    if (length(want) > length(first$sql)) {
        q$cap <- NULL
        expect_identical(XtX:::xtx_sql_request(D2, q$op, q)$sql, want[-seq_along(first$sql)], info = case$name)
    }
    ## each item has a statement, a column in it and a set that owns it
    expect_true(
        all(first$items[, 1L] < length(first$sql)) && all(first$items[, 2L] >= 1L) && all(first$items[, 3L] >= 1L),
        info = case$name
    )
}

## Predictions of remote designs through the core SQL generator (Kata h7xr,
## was test_remote_h7xr.R; xtx_sqlpred_*() in core/sql.c): the three ways a
## term's values are read (a list by the code, a test of each level for
## sparse columns, a joined VALUES table for text), the logical and ENUM
## codes, the selected columns of a design (select = TRUE), levels that need
## quoting, missing keys, and the core's refusal of an incomplete
## description. Same values as in memory.
same <- function(a, b, tol = 1e-8) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

set.seed(20261209)
n <- 500
tl <- c("it's", "été", paste0("t", 1:10))
d <- data.frame(
    id = seq_len(n),
    x = rnorm(n),
    z = runif(n) + 0.5,
    e = factor(sample(c("p", "q", "r", "s"), n, TRUE), levels = c("s", "q", "p", "r", "unused")),
    h = sample(c("aa", "bb", "cc"), n, TRUE),
    b = sample(c(TRUE, FALSE), n, TRUE),
    tf = sample(tl, n, TRUE)
)
d$y <- rnorm(n)
d$e[5] <- NA
d$h[9] <- NA
d$b[13] <- NA
d$tf[17] <- NA
DBI::dbWriteTable(con, "pd", d)
m <- DBI::dbReadTable(con, "pd")
m <- m[order(m$id), ]
rownames(m) <- m$id

## values: dense and selected columns, every kind of key
check <- function(f, info) {
    D <- design_matrix(f, con, table = "pd", na.action = stats::na.pass)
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
expect_true(grepl("enum_code(", one$preds, fixed = TRUE)) # the code of an ENUM, in constant time
expect_true(grepl("^CAST\\(\\(enum_code\\(.*\\) \\+ 1\\) = [0-9]+ AS DOUBLE\\)$", one$preds)) # a test of one level
expect_identical(one$joins, "")
dense <- XtX:::xtx_sql_predict(D1, matrix(rnorm(ncol(D1)), ncol = 1L))
expect_true(grepl("list_extract([", dense$preds, fixed = TRUE)) # a list of the values by the code
expect_true(grepl("(s.h) AS VARCHAR) = xtx_p1.k1", dense$joins, fixed = TRUE)) # h is text: joined
Dt <- design_matrix(~tf, con, table = "pd")
pt <- XtX:::xtx_sql_predict(Dt, matrix(rnorm(ncol(Dt)), ncol = 1L))
expect_true(grepl("^ LEFT JOIN \\(VALUES \\(", pt$joins)) # text: a joined table of the values
expect_true(grepl("'it''s'", pt$joins, fixed = TRUE)) # quoted as the driver does
expect_true(grepl("xtx_p1.v1", pt$preds, fixed = TRUE))
expect_true(
    grepl("CAST((s.tf) AS VARCHAR) = xtx_p1.k1", pt$joins, fixed = TRUE) ||
        grepl("(s.tf) = xtx_p1.k1", pt$joins, fixed = TRUE)
)
## a column of zeros, and the selection of no term
expect_identical(XtX:::xtx_sql_predict(D1, matrix(0, ncol(D1), 2L))$preds[1L] != "", TRUE)

## levels that the type orders otherwise: the code is looked up in the type, a level the fit does not know is NULL
nd <- d[d$id %% 3 == 0, ]
nd$e <- factor(as.character(nd$e), levels = c("zz", "r", "p", "q", "s"))
DBI::dbWriteTable(con, "pnd", nd)
ndm <- DBI::dbReadTable(con, "pnd")
fit <- lm(y ~ x + e + h, m)
Dn <- suppressMessages(design_matrix(fit, newdata = con, table = "pnd"))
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
expect_error(
    .Call(
        XtX:::C_xtx_c_sql_predict,
        args,
        XtX:::xtx_sql_kw(D1),
        vector("list", length(D1$vars)),
        rep(FALSE, length(D1$vars)),
        vector("list", length(D1$vars)),
        vector("list", np),
        vector("list", np),
        vector("list", np),
        matrix(0, ncol(D1), 1L),
        FALSE
    ),
    "incomplete"
)

## Statements of remote designs written by the core (Kata wby8, was
## test_remote_wby8.R): the na.pass conditions and queries, DISTINCT/count
## queries, the levels query and the compression estimate. The text is what
## the R engine sent before the generator wrote it (kept here as sprintf()
## templates), so that every host sends the same bytes; the statements also
## run, and the request of a na.pass design gives the statements the engine
## sends.
txt <- XtX:::xtx_sql_text
D0 <- list(src = list(holder = list2env(list(con = con))))

## conditions: a factor, a numeric expression, host-evaluated inputs (doubles also tested for NaN)
expect_identical(txt(D0, "var_ok", 1L, "a b", NULL, NULL, logical()), "(s.\"a b\" IS NOT NULL)")
expect_identical(txt(D0, "var_ok", 2L, "l", NULL, NULL, logical()), "(s.l IS NOT NULL)")
expect_identical(txt(D0, "var_ok", 3L, NULL, "x + 1", NULL, logical()), "((x + 1) IS NOT NULL AND NOT isnan(x + 1))")
expect_identical(
    txt(D0, "var_ok", 3L, NULL, c("p1", "p2", "p1"), NULL, logical()),
    "((p1) IS NOT NULL AND NOT isnan(p1)) AND ((p2) IS NOT NULL AND NOT isnan(p2))"
)
expect_identical(
    txt(D0, "var_ok", 4L, NULL, NULL, c("u", "group", "u", "v"), c(TRUE, FALSE, TRUE, FALSE)),
    "(s.u IS NOT NULL AND NOT isnan(s.u)) AND (s.\"group\" IS NOT NULL) AND (s.v IS NOT NULL)"
)
expect_identical(txt(D0, "var_ok", 4L, NULL, NULL, NULL, logical()), "TRUE")
expect_identical(txt(D0, "all_ok", c("a", "TRUE", "b")), "(a) AND (TRUE) AND (b)")
expect_identical(txt(D0, "all_ok", character()), "TRUE")
expect_identical(txt(D0, "filter_ok", c("a", "TRUE", "b", "a")), "(a) AND (b)")
expect_identical(txt(D0, "filter_ok", c("TRUE", "TRUE")), "TRUE")
expect_identical(txt(D0, "filter_ok", character()), "TRUE")

## missing-value queries
expect_identical(
    txt(D0, "na_terms", "SELECT * FROM t", c("c1", "c2")),
    paste0(
        "SELECT SUM(CASE WHEN COALESCE(c1, FALSE) THEN 0 ELSE 1 END) AS __xtx_bad1, ",
        "SUM(CASE WHEN COALESCE(c2, FALSE) THEN 0 ELSE 1 END) AS __xtx_bad2 FROM (SELECT * FROM t) AS s"
    )
)
expect_identical(txt(D0, "count", "SELECT 1", NULL), "SELECT COUNT(*) AS n FROM (SELECT 1) AS s")
expect_identical(txt(D0, "count", "SELECT 1", "x > 0"), "SELECT COUNT(*) AS n FROM (SELECT 1) AS s WHERE x > 0")
expect_identical(
    txt(D0, "count_missing", "SELECT 1", "x + 1"),
    "SELECT COUNT(*) AS n FROM (SELECT 1) AS s WHERE (x + 1) IS NULL OR isnan(x + 1)"
)

## DISTINCT and the levels
expect_identical(
    txt(D0, "distinct", "SELECT 1", "TRUE", c("a", "order"), NULL),
    "SELECT DISTINCT s.a, s.\"order\" FROM (SELECT 1) AS s WHERE TRUE"
)
expect_identical(
    txt(D0, "distinct", "SELECT 1", "TRUE", "a", "v"),
    "SELECT DISTINCT s.a AS v FROM (SELECT 1) AS s WHERE TRUE"
)
expect_identical(
    txt(D0, "levels", "SELECT 1", "TRUE", c("s.a", "s.b"), FALSE),
    "SELECT DISTINCT s.a AS k1, s.b AS k2 FROM ( SELECT 1 ) AS s WHERE TRUE "
)
expect_identical(
    txt(D0, "levels", "SELECT 1", "f", "s.a", TRUE),
    "SELECT s.a AS k1, COUNT(*) AS n FROM ( SELECT 1 ) AS s WHERE f GROUP BY ALL"
)
expect_identical(
    txt(D0, "levels", "SELECT 1", "f", c("s.a", "s.b"), TRUE),
    paste0(
        "SELECT s.a AS k1, s.b AS k2, hex(create_sort_key(s.a, 'ASC NULLS LAST', s.b, 'ASC NULLS LAST')) AS tuple, ",
        "COUNT(*) AS n FROM ( SELECT 1 ) AS s WHERE f GROUP BY ALL"
    )
)
expect_identical(
    txt(D0, "tuple", c("s.a", "s.b")),
    "hex(create_sort_key(s.a, 'ASC NULLS LAST', s.b, 'ASC NULLS LAST'))"
)

## the compression estimate
expect_identical(
    txt(D0, "est_sample", "SELECT 1", NULL, 100, c("x", "y z"), "TRUE"),
    paste0(
        "SELECT COUNT(*) AS n, approx_count_distinct(s.x) AS d1, approx_count_distinct(s.\"y z\") AS d2 ",
        "FROM (SELECT 1) AS s TABLESAMPLE 10000 ROWS WHERE TRUE"
    )
)
expect_identical(
    txt(D0, "est_sample", "SELECT 1", "tbl", 2e6, "x", "f"),
    "SELECT COUNT(*) AS n, approx_count_distinct(s.x) AS d1 FROM tbl AS s TABLESAMPLE 0.1% (system) WHERE f"
)
expect_identical(
    txt(D0, "est_patterns", "SELECT 1", "TRUE", c("x", "g"), c("z + 1")),
    "SELECT COUNT(*) AS n, approx_count_distinct(hash(s.x, s.g, (z + 1))) AS est FROM (SELECT 1) AS s WHERE TRUE"
)
expect_identical(
    txt(D0, "est_patterns", "SELECT 1", "TRUE", character(), "z"),
    "SELECT COUNT(*) AS n, approx_count_distinct(hash((z))) AS est FROM (SELECT 1) AS s WHERE TRUE"
)

## on a design: the statements run, and the na.pass request leaves out the terms with a missing value
set.seed(1)
n <- 200
dd <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    f = sample(c("a", "b", "c"), n, TRUE),
    g = sample(c("u", "v"), n, TRUE),
    stringsAsFactors = FALSE
)
dd$x[c(3, 50)] <- NA
dd$f[7] <- NA
DBI::dbWriteTable(con, "sd", dd)
spec <- design_matrix(~ x + z + f + g, dd[-c(3, 7, 50), ])
Dp <- design_matrix(spec, con, table = "sd")
expect_identical(Dp$na, "pass")
bad <- XtX:::xtx_sql_na_parts(Dp)
expect_true(any(bad) && !all(bad))
expect_identical(Dp$n, as.numeric(n))
expect_identical(XtX:::xtx_remote_filter(Dp), "TRUE")
ys <- "s.y"
q <- list(ys = ys, gram = TRUE, bad = bad)
want <- XtX:::xtx_sql_moments(Dp, ys, sql_only = TRUE)
expect_identical(XtX:::xtx_sql_request(Dp, "moments", q)$sql, want)
## (without the exclusion the request has more sums)
expect_false(identical(XtX:::xtx_sql_request(Dp, "moments", list(ys = ys, gram = TRUE))$sql, want))
## the products are those of the dense computation (NA where it has NA)
M <- design_matrix(spec, dd)
expect_identical(is.na(crossprod(Dp)), is.na(crossprod(M)))
expect_equal(colSums(Dp)[!is.na(colSums(M))], colSums(M)[!is.na(colSums(M))])

## na.omit: the filter is the conditions of the variables, the same statement as before
Do <- design_matrix(y ~ x + f, con, table = "sd")
expect_identical(nrow(Do), as.numeric(sum(complete.cases(dd[c("y", "x", "f")]))))
expect_identical(XtX:::xtx_remote_distinct(Do, "g")[[1L]][order(XtX:::xtx_remote_distinct(Do, "g")[[1L]])], c("u", "v"))
est <- XtX:::xtx_compress_estimate(Do, c("f", "g"), nrow(Do))
expect_equal(unname(est[["rows"]]), nrow(Do))
expect_true(est[["est"]] >= 1 && est[["est"]] <= 12)
est <- XtX:::xtx_compress_estimate(Do, "z", nrow(Do))
expect_true(is.finite(est[["est"]]) || is.infinite(est[["est"]]))

test_con_done(con)
