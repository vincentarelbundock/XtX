if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

d <- data.frame(x = c(0, 1, 3, 2, 2, 9), y = c(1, 1, NA, 1, 4, NA),
                g = c(2, 2, 2, 1, 1, 3), f = c("b", "b", "b", "a", "a", "a"),
                w = c(1, 2, 0, 3, 1, 0))
d$large <- 1e15 + d$x
D <- design_matrix(~x + f, d)
g <- design_groups(D, d["g"])
expect_equal(design_statistic(D, "var"), apply(as.matrix(D), 2, var))
expect_equal(design_statistic(D, "sd"), apply(as.matrix(D), 2, sd))
expect_equal(design_statistic(D, "min"), apply(as.matrix(D), 2, min))
expect_equal(design_statistic(D, "max"), apply(as.matrix(D), 2, max))
expect_equal(design_statistic(D, "varying", g), setNames(c(FALSE, TRUE, FALSE), colnames(D)))
expect_equal(design_statistic(d$y, "varying", g), TRUE)
expect_true(is.na(design_statistic(d$y, "varying")))
expect_equal(design_statistic(d$y, "nobs"), 4)
expect_equal(design_statistic(d$y, "var", weights = d$w), var(rep(d$y, d$w)))
expect_equal(design_statistic(d$large, "var", weights = d$w), var(rep(d$x, d$w)))
expect_equal(design_statistic(D, "sd", d$g), design_statistic(D, "sd", g))
expect_equal(design_statistic(D, "sd", list(g, g)), rep(list(design_statistic(D, "sd", g)), 2))
expect_equal(design_statistic(D[, c(3, 1, 3)], "max"), apply(as.matrix(D)[, c(3, 1, 3)], 2, max))
expect_true(is.na(design_statistic(1, "sd")))
expect_true(is.na(design_statistic(numeric(), "min")))
expect_true(is.na(design_statistic(numeric(), "varying")))
expect_error(design_statistic(d$x, "var", weights = d$w + 0.1), "integers")
expect_error(design_statistic(d$x, "nobs", weights = d$w), "weights")

check_backend <- function(con) {
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(~x + f, con, table = "d")
    gr <- design_groups(R, "g")
    empty <- design_matrix(~0, con, table = "d")
    expect_equal(design_statistic(empty, "sd"), numeric())
    expect_equal(dim(design_statistic(empty, "nobs", "g")), c(3L, 0L))
    y <- with(R, y)
    for (s in c("var", "sd", "min", "max", "nobs", "varying")) {
        expect_equal(design_statistic(R, s), design_statistic(D, s), info = s)
        expect_equal(design_statistic(R, s, gr), design_statistic(D, s, g), info = s)
        expect_equal(design_statistic(y, s, gr), design_statistic(d$y, s, g), info = s)
        expect_equal(design_statistic(y, s), design_statistic(d$y, s), info = s)
    }
    expect_equal(design_statistic(R, "min", by = "g"), design_statistic(D, "min", g))
    expect_equal(design_statistic(R, "sd", gr, "w"), design_statistic(D, "sd", g, d$w))
    expect_equal(design_statistic(y, "var", gr, with(R, w)), design_statistic(d$y, "var", g, d$w))
    expect_equal(design_statistic(with(R, large), "var", weights = with(R, w)), var(rep(d$x, d$w)))
    expect_error(design_statistic(R, "var", weights = with(R, w - 1)), "frequency|Frequency")
    lazy <- design_groups(R, "g", lazy = TRUE)
    m <- design_statistic(R, "sd", lazy)
    expect_true(inherits(m, "xtx_group_stat"))
    expect_equal(as.matrix(m), design_statistic(D, "sd", g))
    out <- design_fuse({crossprod(gr %*% design_statistic(R, "nobs", by = gr))})
    expect_equal(out, unname(crossprod(design_statistic(D, "nobs", g)[g$codes, ])))
}
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    check_backend(con)
    test_con_done(con)
}
if (requireNamespace("RSQLite", quietly = TRUE)) {
    con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    check_backend(con)
    DBI::dbDisconnect(con)
}
