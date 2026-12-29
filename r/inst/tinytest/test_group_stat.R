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
        ## Column lookup no longer learns unrelated factor levels. Resolve
        ## the design width before measuring the grouped reductions on D.
        if (inherits(x, "xtx_remote")) expect_equal(ncol(x), 3L)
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
log <- new.env()
op <- options(xtx.sql_log = log)
center <- function(Z) {
    g <- design_groups(Z, "cyl")
    W <- Z - g %*% design_statistic(Z, "mean", by = g)
    crossprod(W)
}
out <- design_fuse({center(D)})
expect_identical(length(log$sql), 1L)
g <- design_groups(D, "cyl")
expect_identical(length(log$sql), 1L)
expect_identical(g$G, 3L)
nq <- length(log$sql)
expect_true(nq > 1L)
expect_identical(g$levels, g[["levels"]])
expect_identical(g[[2L]], g$G)
expect_identical(length(log$sql), nq)
for (mode in c("scores", "gram", "within")) {
    g <- design_groups(D, "cyl")
    log$sql <- NULL
    result <- design_fuse({
        k <- g$G
        A <- switch(mode,
            scores = crossprod(g, Z),
            gram = crossprod(crossprod(g, Z)),
            within = crossprod(Z - g %*% design_statistic(Z, "mean", by = g)))
        list(k = k, A = A)
    })
    expect_identical(result$k, 3L)
    expect_identical(g$G, 3L)
    if (mode == "scores") expect_identical(rownames(result$A), as.character(g$levels$cyl))
    expect_identical(length(log$sql), 1L, info = mode)
    if (mode == "scores") {
        expect_equal(crossprod(g, Z), result$A)
        expect_equal(as.vector(g$codes), match(d$cyl[-1], sort(unique(d$cyl[-1]))))
    }
}
log$sql <- NULL
expect_identical(design_fuse({design_groups(D, "cyl")$G}), 3L)
expect_identical(length(log$sql), 1L)
expect_true(startsWith(log$sql, "SELECT COUNT(*) AS ng"))
options(op)
expect_equal(out, center(D))
bad <- design_groups(D, "hp")
expect_error(bad$levels, "missing values")
expect_error(design_fuse({s <- crossprod(bad, D); crossprod(s)}), "missing values")
DBI::dbDisconnect(con)
