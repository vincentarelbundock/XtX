if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

d <- data.frame(x = rep(1:3, 4), z = rep(c(1, 2), each = 6),
                y = c(4, 1, -2, 8, 2, 0, -3, 1, 8, 2, -4, 2))
compressed <- function(D, y, g, analyze = FALSE) {
    result <- design_fuse({
        S <- crossprod(g, cbind(1, D, y, y * y))
        G <- crossprod(S[, 2:5, drop = FALSE] / sqrt(S[, 1]))
        out <- list(G = G, n = sum(S[, 1]), yy = sum(S[, 6]))
        list(out = out, plan = design_explain(out, analyze = TRUE))
    })
    if (analyze) result else result$out
}
D <- design_matrix(~x + z, d)
ref <- compressed(D, d$y, design_groups(D, d[c("x", "z")]))
ref$G[4L, 4L] <- ref$yy
expect_equal(unname(ref$G), unname(crossprod(cbind(as.matrix(D), d$y))))

check <- function(con, duck) {
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(~x + z, con, table = "d")
    y <- with(R, y)
    g <- design_groups(R, c("x", "z"))
    if (!duck) invisible(g$G)
    fit <- compressed(R, y, g, TRUE)
    expect_identical(fit$plan$statements$host_rows, if (duck) rep(1L, 3) else 1L)
    expect_true("compressed Gram" %in% fit$plan$optimizations)
    expect_equal(fit$out$n, nrow(d))
    fit$out$G[4, 4] <- fit$out$yy
    expect_equal(fit$out$G, ref$G)
    expect_equal(g$G, 6L)

    ## Repeated and reordered columns retain labels.
    a <- design_fuse({
        S <- design_statistic(R, "sum", by = g)
        crossprod(S[, c(3, 2, 2), drop = FALSE] / sqrt(S[, 1]))
    })
    expect_equal(a, crossprod(as.matrix(D)[, c(3, 2, 2)]))

    ## Missing values invalidate only products of their own columns.
    missing <- with(R, ifelse(x == 1, NA_real_, y))
    a <- design_fuse({
        S <- crossprod(g, cbind(1, R, missing))
        list(G = crossprod(S / sqrt(S[, 1])), total = sum(S[, 5]))
    })
    expect_true(is.na(a$total))
    expect_true(all(is.na(a$G[, 5])) && all(is.na(a$G[5, ])))
    expect_equal(a$G[2:4, 2:4], crossprod(as.matrix(D)))

    ## A zero total is not a valid cell count. Fall back to ordinary
    ## division, including 0/0, instead of dropping the cell.
    zero <- with(R, x - 1)
    plain <- crossprod(g, cbind(zero, R))
    a <- design_fuse({
        S <- crossprod(g, cbind(zero, R))
        crossprod(S / sqrt(S[, 1]))
    })
    expect_equal(a, crossprod(plain / sqrt(plain[, 1])))

    ## A column from a different reduction need not have matching rows.
    plan <- design_fuse({
        S <- crossprod(g, R)
        T <- crossprod(g, cbind(1, y))
        design_explain(crossprod(S / sqrt(T[, 1])))
    })
    expect_false("cell_gram" %in% plan$operation)
}
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    check(con, TRUE)
    test_con_done(con)
}
if (requireNamespace("RSQLite", quietly = TRUE)) {
    con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    check(con, FALSE)
    DBI::dbDisconnect(con)
}
