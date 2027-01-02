if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

d <- data.frame(x = rep(1:3, 4), z = rep(c(1, 2), each = 6),
                y = c(4, 1, -2, 8, 2, 0, -3, 1, 8, 2, -4, 2))
compressed <- function(D, y, g) {
    S <- crossprod(g, cbind(1, D, y, y * y))
    G <- if (is.matrix(S)) crossprod(S[, 2:5] / sqrt(S[, 1])) else
        crossprod(S, columns = 2:5, normalize = 1)
    totals <- colSums(S)
    list(G = G, n = unname(totals[1]), yy = unname(totals[6]))
}
D <- design_matrix(~x + z, d)
ref <- compressed(D, d$y, design_groups(D, d[c("x", "z")]))
ref$G[4L, 4L] <- ref$yy
expect_equal(unname(ref$G), unname(crossprod(cbind(as.matrix(D), d$y))))

check <- function(con, duck) {
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(~x + z, con, table = "d")
    y <- with(R, y)
    g <- design_groups(R, c("x", "z"), lazy = TRUE)
    if (!duck) invisible(g$G)
    probe <- record_queries(compressed(R, y, g))
    expect_identical(probe$log$rows[probe$log$fn == "dbGetQuery"], c(1L, 1L))
    fit <- probe$value
    expect_equal(fit$n, nrow(d))
    fit$G[4, 4] <- fit$yy
    expect_equal(fit$G, ref$G)
    expect_equal(g$G, 6L)

    S <- design_statistic(R, "sum", by = g)
    a <- crossprod(S, columns = c(3, 2, 2), normalize = 1)
    expect_equal(a, crossprod(as.matrix(D)[, c(3, 2, 2)]))
    expect_error(crossprod(S, columns = 4, normalize = 1))
    expect_error(crossprod(S, normalize = 1:2))

    missing <- with(R, ifelse(x == 1, NA_real_, y))
    S <- crossprod(g, cbind(1, R, missing))
    G <- crossprod(S, normalize = 1)
    expect_true(is.na(colSums(S)[5]))
    expect_true(all(is.na(G[, 5])) && all(is.na(G[5, ])))
    expect_equal(G[2:4, 2:4], crossprod(as.matrix(D)))

    zero <- with(R, x - 1)
    S <- crossprod(g, cbind(zero, R))
    plain <- as.matrix(S)
    expect_equal(crossprod(S, normalize = 1), crossprod(plain / sqrt(plain[, 1])))
    expect_error(crossprod(S, normalize = plain[, 1]))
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
