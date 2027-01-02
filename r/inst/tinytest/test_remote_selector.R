if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    con <- test_con()
    on.exit(test_con_done(con), add = TRUE)
    d <- data.frame(
        id = 1:12, x = as.double(1:12), f = rep(c("A", "B", "C", "D"), 3L),
        w = rep(c(1, -2, 3), 4L), z = rep(c(Inf, NA_real_, 2), 4L)
    )
    DBI::dbWriteTable(con, "obs", d)
    form <- ~ x * f + z
    D <- design_matrix(form, con, table = "obs", na.action = stats::na.pass)
    M <- model.matrix(form, model.frame(form, d, na.action = stats::na.pass))
    values <- function(column) {
        a <- as.data.frame(column, keep = "id")
        unname(as.matrix(a[order(a$id), -1L, drop = FALSE]))
    }

    ## The unused z must never enter a selected expression, even as z * 0.
    j <- c(ncol(M), 1L, 2L, 3L, ncol(M))
    S <- M[, j, drop = FALSE]
    expect_identical(values(XtX:::xtx_design_columns(D[, j])), unname(S))
    scaled <- (D * "w")[, j]
    k <- c(4L, 1L, 5L, 2L)
    expect_identical(values(XtX:::xtx_design_columns(scaled[, k])), unname(S[, k] * d$w))

    ## A genuine product of a subset still uses the coefficients of each copy.
    B <- matrix(seq_len(length(j) * 2L), ncol = 2L)
    expect_identical(values(scaled %*% B), unname((S * d$w) %*% B))
    expect_identical(values(D %*% rep(1, ncol(M))), unname(M %*% rep(1, ncol(M))))

    expect_identical(XtX:::xtx_sql_predict(D, positions = integer())$preds, character())
    expect_identical(unclass(XtX:::xtx_p_columns(D, integer()))$sql, character())
    for (bad in list(0L, NA_integer_, ncol(M) + 1L, 1.5)) {
        expect_error(XtX:::xtx_sql_predict(D, positions = bad), "selector")
    }

    ## A genuine zero contrast still reads its factor, and its interaction
    ## must distinguish a missing multiplier from an infinite one.
    ## B occurs only on a row with missing x, so only na.pass learns it.
    z <- data.frame(id = 1:4, f = c("A", "B", NA, "A"), x = c(2, NA, 3, Inf))
    DBI::dbWriteTable(con, "zeros", z)
    ctr <- list(f = matrix(0, 2L, 1L))
    Z <- design_matrix(~ x * f, con, table = "zeros", contrasts.arg = ctr, na.action = stats::na.pass)
    ref <- model.matrix(~ x * f, model.frame(~ x * f, z, na.action = stats::na.pass), contrasts.arg = ctr)
    expect_identical(values(XtX:::xtx_design_columns(Z[, 3:4])), unname(ref[, 3:4]))
    for (action in list(stats::na.omit, stats::na.exclude)) {
        expect_error(ncol(design_matrix(~ x * f, con, table = "zeros", na.action = action)), "contrasts")
    }

    ## A selector must keep the design's level checks until its rows are read.
    selected <- XtX:::xtx_design_columns(D[, j])
    DBI::dbExecute(con, "UPDATE obs SET f = 'new' WHERE id = 1")
    expect_error(values(selected), "which is not one of its levels|new level")
})
