## Lookup columns (R/primitives_lookup.R): xtx_c_lookup(), xtx_c_cbind() and
## xtx_c_const(), in memory against base R, and remotely against memory.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
xtx_c_lookup <- XtX:::xtx_c_lookup
xtx_c_cbind <- XtX:::xtx_c_cbind
xtx_c_const <- XtX:::xtx_c_const
xtx_p_collect <- XtX:::xtx_p_collect
xtx_p_mult <- XtX:::xtx_p_mult
xtx_p_groupsum <- XtX:::xtx_p_groupsum

set.seed(11)
n <- 200
d <- data.frame(
    code = sample(0:6, n, TRUE),
    a = sample(c("u", "v", "w"), n, TRUE),
    b = sample(1:4, n, TRUE),
    x = rnorm(n),
    y = rnorm(n)
)
d$a[3] <- NA
vals <- c(10, 20, 30, 40, 50) # codes 1..5; 0 and 6 have no value
lv <- data.frame(a = c("u", "u", "v", "w"), b = c(1L, 2L, 1L, 4L), stringsAsFactors = FALSE)
lvals <- c(1.5, 2.5, 3.5, 4.5)

## in memory
ref_codes <- ifelse(d$code >= 1 & d$code <= 5, vals[pmax(d$code, 1)], NA)
expect_equal(xtx_c_lookup(vals, d$code), ref_codes)
key <- paste(d$a, d$b)
ref_lv <- lvals[match(key, paste(lv$a, lv$b))]
ref_lv[is.na(d$a)] <- NA
expect_equal(xtx_c_lookup(lvals, d[c("a", "b")], lv), ref_lv)
dd <- d
dd$a <- factor(dd$a)
expect_equal(xtx_c_lookup(lvals, dd[c("a", "b")], lv), ref_lv)
expect_equal(xtx_c_lookup(c(7, 8), c("p", "q", "r"), data.frame(k = c("q", "p"))), c(8, 7, NA))
expect_equal(xtx_c_cbind(1:3, 4:6), cbind(1:3, 4:6))
expect_equal(xtx_c_const(1:4, 2), rep(2, 4))
expect_error(xtx_c_lookup(lvals, d["a"], lv), "numbers of columns")
## several columns of values: one lookup
vm <- cbind(vals, -vals)
expect_equal(xtx_c_lookup(vm, d$code), cbind(ref_codes, -ref_codes), check.attributes = FALSE)
expect_equal(
    xtx_c_lookup(cbind(lvals, 2 * lvals), d[c("a", "b")], lv),
    cbind(ref_lv, 2 * ref_lv),
    check.attributes = FALSE
)
## col_compute() is the identity in memory
expect_identical(col_compute(d$x), d$x)

if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    d$.row <- seq_len(n)
    DBI::dbWriteTable(con, "d", d)
    D <- design_matrix(~x, con, table = "d", na.action = na.pass)
    rc <- function(sql) XtX:::xtx_column(D, sql)
    row <- rc("s.\".row\"")
    ## integer codes; values of rows in the database have no order: carry
    ## the row number through the same frame
    lk <- xtx_c_lookup(vals, rc("s.code"))
    got <- xtx_p_collect(xtx_c_cbind(row, lk))
    expect_equal(got[order(got[, 1]), 2], ref_codes)
    ## keys of several columns, character and integer
    lk2 <- xtx_c_lookup(lvals, xtx_c_cbind(rc("s.a"), rc("s.b")), lv)
    got <- xtx_p_collect(xtx_c_cbind(row, lk2))
    expect_equal(got[order(got[, 1]), 2], ref_lv)
    ## several columns of values
    lkm <- xtx_c_lookup(vm, rc("s.code"))
    got <- xtx_p_collect(xtx_c_cbind(row, lkm))
    expect_equal(unname(got[order(got[, 1]), 2:3]), unname(cbind(ref_codes, -ref_codes)))
    lkm2 <- xtx_c_lookup(cbind(lvals, 2 * lvals), xtx_c_cbind(rc("s.a"), rc("s.b")), lv)
    got <- xtx_p_collect(xtx_c_cbind(row, lkm2))
    expect_equal(unname(got[order(got[, 1]), 2:3]), unname(cbind(ref_lv, 2 * ref_lv)))
    ## a frozen column as a table: same sums, rows of the design only
    Ds <- D[DBI::SQL("code > 2"), ]
    fz <- col_compute(design_column(Ds, DBI::SQL("x + 1")))
    expect_equal(sum(fz), sum(d$x[d$code > 2] + 1))
    expect_true(grepl("^SELECT \\* FROM", unclass(fz)$frame$src$select))
    ## chained on a product: the lookup keeps the columns of the later frame
    ## (both pending: bound one on the other at the first use)
    b <- c(0.5, 2)
    xb <- xtx_p_mult(D, b)
    f <- xb + xtx_c_lookup(vals, rc("s.code"))
    got <- xtx_p_collect(xtx_c_cbind(row, f))
    expect_equal(got[order(got[, 1]), 2], 0.5 + 2 * d$x + ref_codes)
    ## sums of lookup columns: NA as sum() gives it, grouped sums
    expect_true(is.na(sum(lk)))
    ok <- xtx_c_lookup(c(1, 1, 1, 1, 1, 1, 1), rc("s.code + 1"))
    expect_equal(sum(ok * rc("s.x")), sum(d$x))
    gs <- xtx_p_groupsum(ok * rc("s.y"), XtX:::xtx_c_codes(rc("s.b"), 4L))
    ref <- rowsum(d$y, d$b)
    expect_equal(unname(gs[, 1]), unname(ref[, 1]))
    expect_equal(sum(xtx_c_const(lk, 3)), 3 * n)
    ## integer codes stay integer remotely
    colname <- function(v) gsub("^\\(s\\.|\"|\\)$", "", unclass(v)$sql)
    ci <- xtx_c_lookup(1:7, rc("s.code + 1"))
    expect_equal(XtX:::xtx_frame_nodes(unclass(ci)$frame)[[1L]]$ref$type, "integer")
    fr <- XtX:::xtx_frame_ready(unclass(ci)$frame, unclass(ci)$sql)
    expect_true(is.integer(
        DBI::dbGetQuery(con, sprintf("SELECT %s AS v FROM (%s) AS s", unclass(ci)$sql, fr$src$select))$v
    ))
    ## xtx_c_groupsums(): several coded groupings in one query, as
    ## xtx_p_groupsum() (NA for a group with a missing value)
    xtx_c_codes <- XtX:::xtx_c_codes
    xtx_c_groupsums <- XtX:::xtx_c_groupsums
    g1 <- xtx_c_codes(rc("s.code + 1"), 7L)
    g2 <- xtx_c_codes(rc("s.b"), 4L)
    m1 <- xtx_c_codes(d$code + 1L, 7L)
    m2 <- xtx_c_codes(d$b, 4L)
    yy <- xtx_c_cbind(rc("s.y"), rc("s.x * s.y"))
    r <- xtx_c_groupsums(yy, list(g1, g2))
    m <- xtx_c_groupsums(cbind(d$y, d$x * d$y), list(m1, m2))
    expect_equal(r, m)
    expect_equal(m[[2]], unname(rowsum(cbind(d$y, d$x * d$y), d$b)), check.attributes = FALSE)
    ## missing values
    r <- xtx_c_groupsums(xtx_c_lookup(vals, rc("s.code")), list(g1, g2))
    m <- xtx_c_groupsums(ref_codes, list(m1, m2))
    expect_equal(r, m)
    ## coded crosstabs: the remote one as in memory
    xtx_p_crosstab <- XtX:::xtx_p_crosstab
    expect_equal(xtx_p_crosstab(g1, g2, rc("s.x")), xtx_p_crosstab(m1, m2, d$x))
    expect_equal(xtx_p_crosstab(g2, g1), xtx_p_crosstab(m2, m1))
    ## columns of one design combine whatever was read before: lk and lk2
    ## were read above, each on its own; a read creates nothing in the
    ## database (no view), and leaves the columns as they were
    nviews <- function() nrow(DBI::dbGetQuery(con, "SELECT * FROM duckdb_views() WHERE temporary AND NOT internal"))
    ## (the new ones: those of earlier lookups can go at any time)
    tables <- function() DBI::dbGetQuery(con, "SELECT table_name FROM duckdb_tables() WHERE temporary")$table_name
    ntables <- function() length(setdiff(tables(), t0))
    byrow <- function(v) {
        got <- xtx_p_collect(xtx_c_cbind(row, v))
        got[order(got[, 1]), -1]
    }
    v0 <- nviews()
    t0 <- tables()
    before <- list(lk, lk2)
    expect_equal(byrow(lk + lk2), ref_codes + ref_lv)
    expect_equal(unname(byrow(xtx_c_cbind(lk, lk2))), unname(cbind(ref_codes, ref_lv)))
    lk3 <- xtx_c_lookup(vals, rc("s.code"))
    expect_equal(ntables(), 1L) # the table of values of the lookup
    expect_equal(byrow(lk2 + lk3), ref_lv + ref_codes)
    expect_equal(byrow(lk3 + lk2 + rc("s.x")), ref_codes + ref_lv + d$x)
    p1 <- xtx_p_mult(D, c(0, 2))
    expect_equal(byrow(p1 - 2 * rc("s.x") + lk), ref_codes)
    expect_equal(byrow(p1 + lk2), 2 * d$x + ref_lv)
    expect_equal(byrow(xtx_p_mult(D, c(0, 1)) + lk + lk2), d$x + ref_codes + ref_lv)
    ## a product read on its own, combined with p1 (read with lk)
    p5 <- xtx_p_mult(D, c(1, 0))
    expect_equal(sum(p5), n)
    expect_equal(byrow(p1 + p5 + lk), 2 * d$x + 1 + ref_codes)
    s15 <- p1 + p5
    expect_equal(byrow(s15 + p5), 2 * d$x + 2)
    ## two projections made separately combine (they were refused before:
    ## each stood on its own view)
    f1 <- xtx_c_freeze(rc("s.x") + 1)
    f2 <- xtx_c_freeze(rc("s.x") + 2)
    expect_equal(byrow(f1 + f2), 2 * d$x + 3)
    expect_equal(byrow(f1 + lk2), d$x + 1 + ref_lv)
    f12 <- xtx_c_freeze(cbind(rc("s.x") + 1, rc("s.x") + 2))
    expect_equal(xtx_p_collect(f12[, 2] - f12[, 1]), rep(1, n))
    ## no read made a view or a table, and the columns read are unchanged
    expect_equal(nviews(), v0)
    expect_equal(ntables(), 1L)
    expect_identical(list(lk, lk2), before)

    ## ---- nodes: products, lookups and projections ----
    nodes <- function(v) names(XtX:::xtx_frame_nodes(unclass(v)$frame))
    ## a product is a node of its column; arithmetic keeps it; reading
    ## changes neither
    pa <- xtx_p_mult(D, c(1, 1))
    expect_equal(length(nodes(pa)), 1L)
    expect_identical(nodes(2 * pa + 1), nodes(pa))
    pa0 <- pa
    expect_equal(sum(pa), sum(1 + d$x))
    expect_equal(sum(pa * 2), 2 * sum(1 + d$x))
    expect_identical(pa, pa0)
    ## the SQL of a read names each node once, and only the nodes it reads
    pq <- xtx_c_cbind(pa, xtx_p_mult(D, c(0, 1)))
    fr <- XtX:::xtx_frame_ready(unclass(pq)$frame, unclass(pq[, 1] - pq[, 1])$sql)
    expect_equal(lengths(regmatches(fr$src$select, gregexpr(paste0(" AS \"?", nodes(pa), "_1"), fr$src$select))), 1L)
    expect_false(grepl(nodes(pq)[2L], fr$src$select, fixed = TRUE))
    ## two products and a lookup, none read
    pb <- xtx_p_mult(D, c(0, 3))
    pc <- xtx_p_mult(D, c(2, 0))
    lk4 <- xtx_c_lookup(vals, rc("s.code"))
    got <- xtx_p_collect(xtx_c_cbind(row, pb - pc + lk4))
    expect_equal(got[order(got[, 1]), 2], 3 * d$x - 2 + ref_codes)
    ## a lookup + product + freeze chain: the frozen column combines with the
    ## columns it was made from, and with a new product
    pe <- xtx_p_mult(D, c(0.5, -1))
    lk5 <- xtx_c_lookup(vals, rc("s.code"))
    fz5 <- xtx_c_freeze(pe * lk5)
    expect_equal(length(nodes(fz5)), 3L)
    got <- xtx_p_collect(xtx_c_cbind(row, fz5 - pe * lk5))
    expect_equal(got[order(got[, 1]), 2], ifelse(is.na(ref_codes), NA_real_, 0))
    pf <- xtx_p_mult(D, c(1, 0))
    got <- xtx_p_collect(xtx_c_cbind(row, fz5 + pf + lk5))
    ref5 <- (0.5 - d$x) * ref_codes + 1 + ref_codes
    expect_equal(got[order(got[, 1]), 2], ref5)
    ## the same chain as a table (compute): a product made later evaluates
    ## on it, and the stored column has no node left
    fzt <- xtx_c_freeze(pe * lk5 + pf, table = TRUE)
    expect_equal(length(nodes(fzt)), 0L)
    pg <- xtx_p_mult(D, c(0, 1))
    got <- xtx_p_collect(xtx_c_cbind(row, fzt + pg))
    expect_equal(got[order(got[, 1]), 2], (0.5 - d$x) * ref_codes + 1 + d$x)
    ## a lookup keyed by a lookup (codes of codes)
    lk6 <- xtx_c_lookup(c(5L, 4L, 3L, 2L, 1L), rc("s.code"))
    lk7 <- xtx_c_lookup(vals, lk6)
    got <- xtx_p_collect(xtx_c_cbind(row, lk7))
    ref7 <- ifelse(d$code >= 1 & d$code <= 5, vals[6L - pmin(pmax(d$code, 1), 5)], NA)
    expect_equal(got[order(got[, 1]), 2], ref7)
    ## columns read one by one still combine afterwards
    r1 <- xtx_c_lookup(vals, rc("s.code"))
    r2 <- xtx_p_mult(D, c(0, 1))
    sum(r2)
    expect_true(is.na(sum(r1)))
    got <- xtx_p_collect(xtx_c_cbind(row, r1 + r2))
    expect_equal(got[order(got[, 1]), 2], ref_codes + d$x)
    expect_equal(nviews(), v0)
    ## a subset of the rows is another design, whose columns do not combine
    ## with those of the first
    Ds2 <- D[DBI::SQL("code > 2"), ]
    expect_equal(sum(Ds2 %*% c(1, 2)), sum(1 + 2 * d$x[d$code > 2]))
    expect_error(xtx_p_mult(Ds2, c(1, 0)) + xtx_p_mult(D, c(1, 0)), "different remote designs")
    test_con_done(con)
}

## codes of keys of several variables (xtx_key_groups(), in turn): the
## levels that occur, sorted by the first variable, then the next, both
## by direct indexing (few pairs) and by hashing (many pairs)
local({
    set.seed(11)
    n <- 5000
    ref <- function(d) {
        key <- do.call(paste, c(lapply(d, function(v) match(v, sort(unique(v)))), sep = "\r"))
        o <- do.call(order, unname(as.list(d)))
        u <- unique(key[o])
        list(codes = match(key, u), G = length(u))
    }
    for (d in list(
        data.frame(a = sample(9, n, TRUE), b = sample(c("y", "X", "z"), n, TRUE)),
        data.frame(a = sample(4000, n, TRUE), b = sample(4000, n, TRUE)),
        data.frame(a = sample(60, n, TRUE), b = round(rnorm(n), 1), c = sample(c(TRUE, FALSE), n, TRUE))
    )) {
        cd <- XtX:::xtx_key_groups(d)
        r <- ref(d)
        expect_identical(cd$codes, r$codes)
        expect_identical(cd$G, r$G)
        expect_identical(cd$n, tabulate(r$codes, r$G))
        first <- match(seq_len(r$G), r$codes)
        for (v in names(d)) {
            expect_equal(cd$levels[[v]], if (is.logical(d[[v]])) as.integer(d[[v]][first]) else d[[v]][first])
        }
    }
})

## keys matched to known levels (xtx_key_match()): variable by variable,
## against the rows of a data frame of the levels; NA for a missing value
## or a key not among the levels, also past 2^52 combinations
local({
    set.seed(12)
    m <- 3000
    lv <- unique(data.frame(
        a = sample(1e5, m, TRUE),
        s = sample(c("p", "Q", "r"), m, TRUE),
        x = round(rnorm(m), 3),
        b = sample(1e5, m, TRUE),
        stringsAsFactors = FALSE
    ))
    new <- lv[sample(nrow(lv), 4000, TRUE), ]
    new$a[1:5] <- NA
    new$s[6:10] <- NA
    new$s[11:15] <- "zz"
    new$x[16:20] <- 99
    ref <- function(d, l) match(do.call(paste, c(d, sep = "\r")), do.call(paste, c(l, sep = "\r")))
    for (v in list(c("a", "s"), c("s", "x"), c("a", "x", "b"), c("a", "b", "x", "s"))) {
        got <- XtX:::xtx_key_match(new[v], lv[v])$codes
        want <- ref(new[v], lv[v])
        want[!stats::complete.cases(new[v])] <- NA_integer_
        expect_identical(got, want)
    }
    ## five variables of about 3,000 values each: more than 2^52 combinations
    l5 <- data.frame(lapply(1:5, function(j) sample(1e6, m)))
    n5 <- l5[sample(m, 2000, TRUE), ]
    n5[1:5, 3] <- -1L
    w5 <- ref(n5, l5)
    expect_true(prod(vapply(l5, function(v) length(unique(v)), 1)) > 2^52)
    expect_identical(XtX:::xtx_key_match(n5, l5)$codes, w5)
    expect_true(all(is.na(w5[1:5])) && !anyNA(w5[-(1:5)]))
    ## integers against doubles: matched on their values
    expect_identical(
        XtX:::xtx_key_match(data.frame(a = c(2L, 5L), b = c("u", "v")), data.frame(a = c(5, 2), b = c("v", "u")))$codes,
        c(2L, 1L)
    )
})

## The temporary table of a lookup goes once nothing refers to it, and not
## before: a filtered design still reads it. (Only the tables of lookups are
## counted: others can go at any time.)
local({
    if (!requireNamespace("duckdb", quietly = TRUE)) return()
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(x = c(1, 2, 4, 7, 9, 3), g = c(1, 1, 2, 2, 3, 3))
    DBI::dbWriteTable(con, "d", d)
    D <- design_matrix(~ x, con, table = "d")
    g <- design_groups(D, "g")
    count <- function() {
        DBI::dbGetQuery(con, "SELECT COUNT(*) AS n FROM duckdb_tables() WHERE temporary AND table_name LIKE 'xtx_lookup%'")$n
    }
    kept <- D[(g %*% c(0, 5, 6)) > 1, ]
    ## (a grouped lookup, whose join reads the first one)
    h <- design_groups(D, "g", lazy = TRUE)
    means <- h %*% design_statistic(with(D, x) * (g %*% c(1, 2, 3)), "mean", by = h)
    for (i in 1:30) design_statistic(g %*% c(i, 2, 3), "sum")
    invisible(gc())
    last <- g %*% c(1, 2, 3)
    expect_true(count() <= 5)
    invisible(gc())
    X <- cbind(1, d$x)
    expect_equal(unname(crossprod(kept)), crossprod(X[d$g > 1, ]))
    expect_equal(design_statistic(last, "sum"), 12, check.attributes = FALSE)
    expect_equal(design_statistic(means, "sum"), sum(d$x * d$g), check.attributes = FALSE)
})
