# The same grouping asked for in different ways gives the same answer, that of
# base R: alone, in a list, twice in a list, with weights, on new data.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

set.seed(4)
n <- 60
d <- data.frame(
    y = round(rnorm(n), 2), x = round(rnorm(n), 2), w = as.double(sample(1:4, n, TRUE)),
    g = sample(c("b", "a", "B", "\u00e9"), n, TRUE), h = sample(c("u", "v", "z"), n, TRUE),
    l = runif(n) > 0.4, i = sample(c(3L, 10L, 7L), n, TRUE), stringsAsFactors = FALSE
)
d$f <- factor(d$g, c("\u00e9", "b", "B", "a", "unused"))
con <- test_con()
DBI::dbWriteTable(con, "d", d)

groups <- function(k) if (is.factor(k)) levels(droplevels(k)) else sort(unique(k), method = "radix")
sums <- function(v, k) {
    u <- groups(k)
    out <- rowsum(v, match(k, u))
    rownames(out) <- as.character(if (is.logical(u)) as.integer(u) else u)
    out
}
same <- function(got, want, info) expect_equal(unname(as.matrix(got)), unname(as.matrix(want)), info = info)

for (where in c("memory", "DuckDB")) {
    memory <- where == "memory"
    D <- if (memory) design_matrix(y ~ x + g, d) else design_matrix(y ~ x + g, con, table = "d")
    G <- function(k) design_groups(D, if (memory) d[k] else k)
    y <- with(D, y)
    w <- if (memory) d$w else with(D, w)
    g <- G("g")
    h <- G("h")

    ## ---- lists ----
    for (by in list(list(g, h, g), list(g, h, G("g")), list(a = g, b = h, c = g))) {
        S <- design_statistic(y, "sum", by = by)
        expect_identical(names(S), names(by), info = where)
        for (j in 1:3) expect_equal(S[[j]], sums(d$y, d[[c("g", "h", "g")[j]]]), info = where)
        same(design_statistic(D, "sum", by = by)[[2L]][, "x"], sums(d$x, d$h), where)
        same(design_statistic(y, "mean", by = by)[[2L]], sums(d$y, d$h) / c(table(d$h)), where)
    }
    if (memory) {
        ## a design that is a combination of two
        C <- D - 0.5 * D
        expect_equal(design_statistic(C, "sum", by = list(g, h)),
                     list(design_statistic(C, "sum", by = g), design_statistic(C, "sum", by = h)))
        same(design_statistic(C, "sum", by = list(h))[[1L]][, "x"], sums(d$x / 2, d$h), where)
    }

    ## ---- weights: w * g is `weights = w` ----
    wy <- sums(d$w * d$y, d$g)
    expect_equal(design_statistic(y, "sum", by = w * g), wy, info = where)
    expect_equal(design_statistic(y, "sum", by = list(w * g, h)), list(wy, sums(d$y, d$h)), info = where)
    expect_equal(design_statistic(y, "mean", by = w * g), wy / c(sums(d$w, d$g)), info = where)
    expect_equal(design_statistic(y, "sd", by = w * g), design_statistic(y, "sd", by = g, weights = w), info = where)
    same(design_statistic(D, "sum", by = w * g)[, "x"], sums(d$w * d$x, d$g), where)
    expect_equal(rowsum(D, w * g), crossprod(w * g, D), info = where)
    lazy <- design_groups(D, if (memory) d["g"] else "g", lazy = TRUE)
    expect_equal(as.matrix(design_statistic(y, "sum", by = w * lazy)), wy, info = where)
    expect_error(design_statistic(y, "sum", by = w * g, weights = w), "once", info = where)
    expect_error(design_statistic(y, "max", by = w * g), "take weights", info = where)
    expect_error(design_statistic(w * g, "counts"), "do not use weights", info = where)

    ## ---- the levels of a grouping code the rows as the grouping does ----
    for (k in c("g", "f", "l", "i")) {
        q <- G(k)
        expect_equal(design_statistic(y, "sum", by = q), sums(d$y, d[[k]]), info = paste(where, k))
        again <- design_groups(D, if (memory) d[k] else k, levels = q$levels)
        expect_equal(sum(again %*% (seq_len(q$G)^2)), sum(match(d[[k]], groups(d[[k]]))^2), info = paste(where, k))
    }
}

## ---- a design on new data keeps the order of a text key ----
D <- design_matrix(y ~ x + g, d)
new <- d[sample(n), ]
for (key in list(new, transform(new, g = factor(g)))) {
    N <- design_matrix(D, key)
    expect_identical(design_groups(N, "g")$levels, design_groups(D, "g")$levels)
    expect_equal(design_statistic(new$y, "sum", by = design_groups(N, "g")), sums(d$y, d$g))
}

## ---- times with a fraction are not merged ----
day <- as.Date("2024-01-01") + sample(c(0, 0.25, 1.5), n, TRUE)
for (t in list(day, as.POSIXct("2024-01-01", tz = "UTC") + as.numeric(day) %% 1, day - as.Date("2024-01-01"))) {
    expect_equal(unname(rowsum(D, t)[, "x"]), unname(rowsum(d$x, as.numeric(t))[, 1L]))
    expect_equal(unname(rowsum(D, t, reorder = FALSE)[, "x"]), unname(rowsum(d$x, as.numeric(t), reorder = FALSE)[, 1L]))
}

## ---- a table that changes: no group takes the name of another ----
for (stat in c("sum", "mean", "max", "sd")) {
    DBI::dbWriteTable(con, "changes", d, overwrite = TRUE)
    R <- design_matrix(~x, con, table = "changes")
    g <- design_groups(R, "h")
    expect_equal(design_statistic(with(R, y), "sum", by = g), sums(d$y, d$h))
    DBI::dbExecute(con, "UPDATE changes SET h = 'zz' WHERE h = 'u'")
    expect_error(design_statistic(with(R, y), stat, by = g), "other groups than before", info = stat)
}
