if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
d <- transform(mtcars, am = as.character(am))
d$wt[1] <- NA
d$hp[2] <- NA
DBI::dbWriteTable(con, "cars", d)
D <- design_matrix(~ wt + am, con, table = "cars", na.action = na.omit)
Z <- cbind(with(D, wt), with(D, mpg))
for (key in list("cyl", "mpg", c("cyl", "am"))) {
    g <- design_groups(D, key, lazy = TRUE)
    h <- design_groups(D, key)
    for (x in list(Z, D, with(D, hp))) {
        for (w in list(NULL, with(D, disp))) {
            log <- new.env()
            op <- options(xtx.sql_log = log)
            m <- design_statistic(x, "mean", by = g, weights = w)
            s <- crossprod(g, x)
            z <- x - g %*% m
            expect_identical(length(log$sql), 0L)
            a <- crossprod(s)
            b <- crossprod(z)
            options(op)
            expect_identical(length(log$sql), 2L)
            expect_true(all(grepl("GROUP BY", log$sql)))
            ref <- design_statistic(x, "mean", by = h, weights = w)
            expect_equal(a, crossprod(crossprod(h, x)))
            expect_equal(b, crossprod(x - h %*% ref))
            expect_equal(as.matrix(m), ref)
            expect_equal(m[, 1L], ref[, 1L])
            expect_equal(m + 1, ref + 1)
        }
    }
}
g <- design_groups(D, "cyl", lazy = TRUE)
W <- Z - g %*% design_statistic(Z, "mean", by = g)
s <- crossprod(g, W)
expect_true(inherits(s, "xtx_group_stat"))
expect_true(max(abs(crossprod(s))) < 1e-16)
expect_equal(crossprod(W - g %*% design_statistic(W, "mean", by = g)), crossprod(W))
DBI::dbDisconnect(con)
