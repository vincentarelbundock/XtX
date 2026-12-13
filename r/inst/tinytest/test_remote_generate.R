## The SQL generator of the C core (core/sql.c, Kata m6nd): identifier quoting
## as the driver does it, the byte order of products, the plan of a scan, and
## the generator's own requests (xtx_sql_request(): what Python calls)
## against the statements of the golden corpus.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(XtX)
source("helpers.R")
con <- test_con()

## quoting: the same as DBI's on plain words, odd names and every keyword in every case
words <- con@reserved_words
x <- c("a", "A", "a b", "group", "Group", "SELECT", "_x", "1a", "x1", "é", "a\"b", "__xtx_v1", "order", "type",
       "left", "default", "year", "name", "a.b", "", "x y\"z", toupper(words), tools::toTitleCase(words), words)
D0 <- list(src = list(holder = list2env(list(con = con))))
expect_identical(XtX:::xtx_qi(D0, x), as.character(DBI::dbQuoteIdentifier(con, x)))
## the table compiled in does the same (on this DuckDB)
q0 <- .Call(XtX:::C_xtx_c_sql_quote, NULL, enc2utf8(x))
expect_identical(q0, as.character(DBI::dbQuoteIdentifier(con, x)))

## products: columns in byte order, whatever the locale; responses and weights after them
expect_identical(XtX:::xtx_sql_prod(c("__xtx_v3_1", "__xtx_v21", "__xtx_v2_1", "__xtx_v3"), NULL, "__xtx_y1"),
                 "__xtx_v21 * __xtx_v2_1 * __xtx_v3 * __xtx_v3_1 * __xtx_y1")
expect_identical(XtX:::xtx_sql_prod(character()), "CAST(1 AS DOUBLE)")
expect_identical(XtX:::xtx_sql_prod(character(), "__xtx_w"), "__xtx_w")
expect_identical(XtX:::xtx_sql_prod(character(), "__xtx_wy", "y"), "y * __xtx_wy")
## weighted, two factors or more: a b w, unless a b overflows or underflows on finite nonzero factors: then 0
## for a zero weight, (w a) b for one that is not finite, otherwise w a b in range, each scaled by a power of 2
## near 1 (as in memory)
h <- function(v) sprintf("round(log2(abs(%s)) / 2)", v)
sc <- function(v) sprintf("(%s * pow(2, -%s) * pow(2, -%s))", v, h(v), h(v))
H <- paste(h("__xtx_w"), "+", h("b"), "+", h("a"))
expect_identical(XtX:::xtx_sql_prod("b", "__xtx_w", "a"), paste(
    "CASE WHEN isfinite(b * a) AND abs(b * a) >= CAST('2.2250738585072014e-308' AS DOUBLE) THEN b * a * __xtx_w",
    "WHEN NOT (isfinite(b) AND isfinite(a)) THEN b * a * __xtx_w",
    "WHEN b = 0 OR a = 0 THEN b * a * __xtx_w WHEN __xtx_w = 0 THEN CAST(0 AS DOUBLE)",
    "WHEN NOT isfinite(__xtx_w) THEN (__xtx_w * b) * a ELSE", sc("__xtx_w"), "*", sc("b"), "*", sc("a"), sprintf("* pow(2, %s) * pow(2, %s) END", H, H)))
## the operands are the columns of the design (the first n1 columns, then the others): a column of two factors
## or more is their product, as in memory, so that a column that is not finite, or rounded to 0, stays so
expect_true(startsWith(XtX:::xtx_sql_prod(c("x", "u", "x", "u"), "__xtx_w", n1 = 2L), paste(
    "CASE WHEN isfinite((u * x) * (u * x)) AND abs((u * x) * (u * x)) >= CAST('2.2250738585072014e-308' AS DOUBLE)",
    "THEN (u * x) * (u * x) * __xtx_w WHEN NOT (isfinite((u * x))) THEN (u * x) * (u * x) * __xtx_w",
    "WHEN (u * x) = 0 THEN")))
expect_true(startsWith(XtX:::xtx_sql_prod(c("v", "u", "x"), "__xtx_w", "y", n1 = 1L),
                       "CASE WHEN isfinite((u * x) * v * y) AND"))
## one operand: the plain product
expect_identical(XtX:::xtx_sql_prod(c("x", "u"), "__xtx_w", n1 = 2L), "u * x * __xtx_w")
expect_identical(XtX:::xtx_sql_vnames(c(2L, 3L, 3L), c(1L, 2L, 2L), c(1L, 1L, 2L)), c("__xtx_v2", "__xtx_v3_1", "__xtx_v3_2"))

## the plan of a scan (a core of its own, without a design): a set within another is summed within
## the larger one; one statement with GROUPING SETS; the owner is the smallest set that has the factors
scan <- function(items, cells = c(3L, 4L, 5L, 2L), by = character(), limit = NA_real_, n = 100) {
    U <- lapply(items, function(i) as.integer(i[[1L]]))
    e <- vapply(items, function(i) i[[2L]], "")
    .Call(XtX:::C_xtx_c_sql_scan, "SELECT 1", cells, by, limit, n, U, e, rep(TRUE, length(e)))
}
p <- scan(list(list(c(1, 2), "x"), list(1, "x"), list(3, "y")))
expect_equal(length(p$sql), 1L)
expect_identical(p$sql, paste0("WITH b AS (SELECT 1) SELECT __xtx_c1, __xtx_c2, __xtx_c3, ",
                               "CAST(GROUPING(__xtx_c1, __xtx_c2, __xtx_c3) AS INTEGER) AS __xtx_gs, ",
                               "COALESCE(SUM(x), 0) AS __xtx_m1, COALESCE(SUM(y), 0) AS __xtx_m2 FROM b GROUP BY GROUPING SETS ((__xtx_c1, __xtx_c2), (__xtx_c3))"))
expect_identical(p$masks[[1L]], c(1L, 6L))
expect_identical(unname(p$items[, 2L]), c(1L, 1L, 2L))      # columns
expect_identical(unname(p$items[, 3L]), c(1L, 1L, 2L))      # owners: item 2 (factor 1) sits in the set (1, 2)
## no items, and sums over the whole table (no key: no GROUP BY; 0 over no rows)
expect_identical(scan(list())$sql, character())
expect_identical(scan(list(list(integer(), "1")))$sql, "WITH b AS (SELECT 1) SELECT COALESCE(SUM(1), 0) AS __xtx_m1 FROM b")
## too many cells for one statement: one per set
big <- scan(list(list(1, "x"), list(2, "x"), list(1, "z")), cells = c(3000L, 3000L, 2L))
expect_equal(length(big$sql), 1L)
big <- scan(list(list(c(1, 2), "x"), list(c(2, 3), "x")), cells = c(4000L, 4000L, 4000L))
expect_equal(length(big$sql), 2L)
expect_identical(unname(big$items[, 1L]), c(0L, 1L))
## the trial of compressed products: LIMIT, and only the one set
tr <- scan(list(list(1, "x")), by = "__xtx_v2", limit = 1e6, n = 50)
expect_true(grepl("MATERIALIZED (SELECT __xtx_v2, __xtx_c1, COALESCE(SUM(x), 0) AS __xtx_m1 FROM b GROUP BY ALL LIMIT 50)", tr$sql, fixed = TRUE))
expect_true(grepl("<= 49$", tr$sql))

## the generator's own requests give the statements the golden corpus recorded
dir <- system.file("remote-golden", package = "XtX")
if (!nzchar(dir)) dir <- file.path("..", "remote-golden")
if (!file.exists(file.path(dir, "statements.txt"))) exit_file("remote golden corpus not found")
source(file.path(dir, "cases.R"))
lines <- readLines(file.path(dir, "statements.txt"))
scans <- list()
i <- 1L
while (i <= length(lines)) {
    h <- strsplit(lines[i], " ")[[1L]]
    k <- as.integer(h[4L])
    if (h[3L] == "scan") scans[[h[2L]]] <- lines[i + seq_len(k)]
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
    expect_true(all(first$items[, 1L] < length(first$sql)) && all(first$items[, 2L] >= 1L) && all(first$items[, 3L] >= 1L), info = case$name)
}
test_con_done(con)
