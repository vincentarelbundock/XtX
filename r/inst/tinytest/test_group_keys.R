# The groups of a key are decided in the C core (c/src/keys.c): the cases of
# golden/groups.txt, which python/tests/test_group_keys.py runs too.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
as_design <- XtX:::as_design
lines <- strsplit(grep("^#", readLines(system.file("golden/groups.txt", package = "XtX"), encoding = "UTF-8"), value = TRUE, invert = TRUE), "\t")
cases <- split(lines, cumsum(vapply(lines, `[[`, "", 1L) == "case"))
rows <- function(case, what) lapply(Filter(function(l) l[1L] == what, case), `[`, -1L)
as_type <- function(l, values) {
    ## (strsplit() drops an empty last field)
    x <- l[-1L]
    x[x == "NA"] <- NA
    switch(l[1L], int = as.integer(x), double = as.double(x), logical = x == "1", text = x, factor = factor(x, levels = values))
}
codes_of <- function(l) as.integer(unlist(l))
expect_true(length(cases) >= 20L)
for (case in cases) {
    info <- case[[1L]][2L]
    values <- unlist(rows(case, "values"))
    key <- lapply(rows(case, "key"), as_type, values)
    names(key) <- paste0("v", seq_along(key))
    known <- lapply(rows(case, "known"), as_type)
    n <- length(key[[1L]])
    if (length(known)) {
        out <- XtX:::xtx_key_match(key, known)
        problem <- codes_of(rows(case, "problem"))
        expect_identical(out$problem, if (length(problem)) problem else 0L, info = info)
        known <- as.data.frame(stats::setNames(known, names(key)))
        D <- as_design(matrix(1, n))
        if (length(problem)) {
            expect_error(design_groups(D, as.data.frame(key), levels = known), "no repeated rows", info = info)
        } else {
            match <- codes_of(rows(case, "match"))
            match[match == 0L] <- NA
            expect_identical(out$codes, match, info = info)
            expect_identical(design_groups(D, as.data.frame(key), levels = known)$codes, match, info = info)
        }
        next
    }
    out <- XtX:::xtx_key_groups(key)
    missing <- codes_of(rows(case, "missing"))
    if (length(missing)) {
        expect_identical(out, missing, info = info)
        expect_error(design_groups(as_design(matrix(1, n)), as.data.frame(key)), names(key)[missing], info = info)
        next
    }
    levels <- lapply(rows(case, "level"), as_type)
    expect_identical(out$codes, codes_of(rows(case, "codes")), info = info)
    expect_identical(unname(as.list(out$levels)), levels, info = info)
    expect_identical(out$n, codes_of(rows(case, "counts")), info = info)
    expect_identical(out$G, length(levels[[1L]]), info = info)
    if (n) {
        g <- design_groups(as_design(matrix(1, n)), as.data.frame(key))
        expect_identical(g$codes, out$codes, info = info)
        expect_identical(g$levels, out$levels, info = info)
    }
}

# many levels, against base R: sorted by radix, texts with long common parts
set.seed(3)
x <- sample(c(rnorm(3000) * 10^sample(-300:300, 3000, TRUE), -1:1), 20000, TRUE)
s <- paste0(strrep("0123456789", sample(0:3, 20000, TRUE)), sample(5000, 20000, TRUE), sample(c("", "é", "Z"), 20000, TRUE))
i <- sample(.Machine$integer.max, 5000)[sample(5000, 20000, TRUE)] * sample(c(-1L, 1L), 20000, TRUE)
for (v in list(x, enc2utf8(s), i)) {
    out <- XtX:::xtx_key_groups(list(v = v))
    u <- sort(unique(v), method = "radix")
    expect_identical(out$levels$v, u)
    expect_identical(out$codes, match(v, u))
    expect_identical(out$n, tabulate(out$codes))
    at <- sample(length(u))
    expect_identical(XtX:::xtx_key_match(list(v), list(u[at])), list(codes = match(v, u[at]), problem = 0L))
}
# bare keys of text sort as the session does: the coder gives the neighbors
# whose order depends on the locale, and the others are in order in any one
open_pairs <- function(x) .Call(XtX:::C_xtx_key_collate, x)
expect_identical(open_pairs(c("firm_01", "firm_02", "firm_10", "firm_9", "firm_x")), 3:4)
expect_identical(open_pairs(c("a", "a1", "b")), 1:2) # a prefix, letters
for (x in list(c("1", "2\u20e3"), c("\u00e91", "\u00e92"), c("1", "2\u00e9"))) expect_identical(open_pairs(x), 1L) # more than ASCII
expect_identical(open_pairs(c("x1a9", "x2")), integer()) # what follows the digits is not compared
for (x in list(character(), "a")) expect_identical(open_pairs(x), integer())
draw <- function(n) {
    chars <- c("a", "B", "-", " ", "1", "2", "0", "9", "\u00e9", "\u0661")
    vapply(seq_len(n), function(i) paste(sample(chars, sample(0:6, 1L), TRUE), collapse = ""), "")
}
in_order <- function() {
    x <- sort(unique(enc2utf8(draw(3000L))), method = "radix")
    i <- setdiff(seq_len(length(x) - 1L), open_pairs(x))
    length(i) > 50L && all(x[i] < x[i + 1L])
}
expect_true(in_order())
if (capabilities("ICU")) {
    ## (with colNumeric, "a9" comes before "a10")
    for (locale in c("en_US", "sk_SK", "fr_CA", "ja", "en@colNumeric=yes", "en@colAlternate=shifted")) {
        icuSetCollate(locale = locale)
        expect_true(in_order(), info = locale)
    }
    icuSetCollate(locale = "default")
}
for (n in c(1L, 2L, 30L, 3000L)) {
    x <- draw(n)
    u <- unique(x)
    u <- u[order(u, method = "shell")]
    expect_identical(XtX:::xtx_vector_codes(x), list(codes = match(x, u), levels = u, counts = tabulate(match(x, u))))
}
# bare factors keep their declared levels and their order, without the unused ones
for (ordered in c(FALSE, TRUE)) {
    f <- factor(c("b", "z", "b", "10", "a", "z"), levels = c("z", "unused", "a", "10", "b", "\u00e9"), ordered = ordered)
    levels <- factor(c("z", "a", "10", "b"), levels = levels(f), ordered = ordered)
    expect_identical(XtX:::xtx_vector_codes(f), list(codes = c(4L, 1L, 4L, 3L, 2L, 1L), levels = levels, counts = c(2L, 1L, 1L, 2L)))
    expect_identical(rownames(design_statistic(matrix(1, 6L), "sum", by = f)), as.character(levels))
}
f[2L] <- NA
expect_error(XtX:::xtx_vector_codes(f), "missing values")
broken <- structure(c(1L, 3L), levels = c("a", "b"), class = "factor")
expect_error(XtX:::xtx_vector_codes(broken), "missing values")

# on a database too, the levels of new data must be distinct
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    DBI::dbWriteTable(con, "d", data.frame(x = 1:3, k = c("a", "b", "c")))
    R <- design_matrix(~x, con, table = "d")
    expect_error(design_groups(R, "k", levels = data.frame(k = c("a", "a"))), "no repeated rows")
    # times to the microsecond, more digits than R writes
    DBI::dbExecute(con, paste(
        "CREATE TABLE t AS SELECT i % 7 AS x, TIMESTAMP '2024-03-01 10:00:00' + (i % 300) * INTERVAL 1 MICROSECOND AS s,",
        "DATE '2024-03-01' + (i % 4)::INT AS d, make_timestamp_ns(1709287200000000000 + i % 3) AS ns FROM range(3000) r(i)"
    ))
    R <- design_matrix(~x, con, table = "t")
    for (k in c("s", "d")) {
        g <- design_groups(R, k)
        again <- design_groups(R, k, levels = g$levels)
        expect_equal(crossprod(R, again %*% seq_len(g$G)), crossprod(R, g %*% seq_len(g$G)), info = k)
        expect_equal(crossprod(R, again %*% seq_len(g$G))[1L], 1500 * (g$G + 1), info = k)
        expect_error(design_groups(R, k, levels = g$levels[c(1L, 1L), , drop = FALSE]), "no repeated rows", info = k)
    }
    # no other statement for a time to the microsecond than for a number
    sent <- function(k) {
        log <- new.env()
        op <- options(xtx.sql_log = log)
        on.exit(options(op))
        g <- design_groups(R, k)
        crossprod(R, g %*% seq_len(g$G))
        length(log$sql)
    }
    expect_identical(sent("s"), sent("d"))
    # times that R cannot hold are an error, also when it can tell them apart
    DBI::dbExecute(con, paste(
        "CREATE TABLE late AS SELECT i AS x, make_timestamp_ns(1709287200000000100 + i * 1000000000) AS second,",
        "make_timestamp_ns(1709287200000001000 + i * 1000000000) AS whole,",
        "TIMESTAMP '2300-01-01 00:00:00.000003' + i * INTERVAL 1 SECOND AS far, TIMESTAMP '9999-12-31 23:59:59.5' AS last,",
        "TIMESTAMP '2024-01-01 00:00:00.000003' + i * INTERVAL 1 HOUR AS near FROM range(3) r(i)"
    ))
    L <- design_matrix(~x, con, table = "late")
    for (k in c("second", "far")) {
        g <- suppressWarnings(design_groups(L, k, lazy = FALSE))
        expect_error(g %*% seq_len(g$G), "more digits than R can hold", info = k)
        expect_error(crossprod(L, design_groups(L, k, levels = g$levels) %*% seq_len(g$G)), "more digits", info = k)
    }
    for (k in c("whole", "last", "near")) {
        g <- suppressWarnings(design_groups(L, k, lazy = FALSE))
        expect_equal(crossprod(L, g %*% seq_len(g$G))[1L], if (k == "last") 3 else 6, info = k)
    }
    expect_error(suppressWarnings(design_groups(R, "ns", lazy = FALSE)), "more digits than R can hold")
    DBI::dbDisconnect(con, shutdown = TRUE)
}

# two times, dates or time differences are compared by their values
start <- as.POSIXct("2024-03-01 10:00:00", tz = "UTC")
D <- as_design(matrix(1, 4L))
for (v in list(start + c(1, 3, 2, 3) / 1e6, as.Date("2024-01-01") + c(1, 3, 2, 3), as.difftime(c(1, 3, 2, 3) / 1e6, units = "mins"))) {
    expect_identical(design_groups(D, data.frame(k = v), levels = data.frame(k = v[c(2L, 1L)]))$codes, c(2L, 1L, NA, 1L))
}
expect_identical(
    XtX:::xtx_key_match(list(as.difftime(c(60, 90), units = "secs")), list(as.difftime(c(1.5, 1), units = "mins")))$codes, 2:1
)

# the scratch memory does not grow with the number of variables (67 MB when it did)
peak <- function(expr) {
    before <- gc(reset = TRUE)[2L, 2L]
    force(expr)
    gc()[2L, ncol(gc())] - before
}
v <- rep(list(seq_len(2e5L)), 8L)
expect_true(peak(.Call(XtX:::C_xtx_key_match, v, v)) < 35)
