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
# on a database too, the levels of new data must be distinct
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    DBI::dbWriteTable(con, "d", data.frame(x = 1:3, k = c("a", "b", "c")))
    R <- design_matrix(~x, con, table = "d")
    expect_error(design_groups(R, "k", levels = data.frame(k = c("a", "a"))), "no repeated rows")
    DBI::dbDisconnect(con, shutdown = TRUE)
}
