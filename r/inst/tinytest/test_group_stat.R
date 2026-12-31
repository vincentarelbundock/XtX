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
out <- design_fuse({
    g <- design_groups(D, "cyl")
    W <- D - g %*% design_statistic(D, "mean", by = g)
    crossprod(W)
})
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
    result <- switch(mode,
        scores = design_fuse({ list(k = g$G, A = crossprod(g, Z)) }),
        gram = design_fuse({ list(k = g$G, A = crossprod(crossprod(g, Z))) }),
        within = design_fuse({ list(k = g$G, A = crossprod(Z - g %*% design_statistic(Z, "mean", by = g))) })
    )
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
expect_true(startsWith(log$sql, "SELECT COUNT(*) AS n "))
options(op)
expect_equal(out, center(D))
bad <- design_groups(D, "hp")
expect_error(bad$levels, "missing values")
expect_error(design_fuse({s <- crossprod(bad, D); crossprod(s)}), "missing values")

## a missing key is an error of every statistic: R's where the result is
## read, the database's where a join or a product reads it
DBI::dbExecute(con, "CREATE TABLE keys AS SELECT * FROM (VALUES (1.0::DOUBLE, 1.0::DOUBLE, NULL::DOUBLE), (2, 1, 1), (3, 2, 'NaN')) t(x, k, m)")
for (where in c("m IS NULL OR k = 1", "NOT isnan(COALESCE(m, 0))", "isnan(COALESCE(m, 0)) OR m = 1")) {
    DBI::dbExecute(con, sprintf("CREATE OR REPLACE VIEW some_keys AS SELECT * FROM keys WHERE %s", where))
    B <- design_matrix(~x, con, table = "some_keys")
    for (stat in c("sum", "mean", "nobs", "min", "max", "var", "sd", "varying")) {
        info <- paste(stat, "where", where)
        expect_error(as.matrix(design_statistic(B, stat, by = design_groups(B, "m"))), "`m` has missing values", info = info)
        if (stat == "varying") next
        g <- design_groups(B, "m", lazy = TRUE)
        s <- design_statistic(B, stat, by = g)
        expect_error(crossprod(s), "^The grouping variable `m` has missing values", info = info)
        expect_error(design_statistic(g %*% s, "sum"), "^The grouping variable `m` has missing values", info = info)
    }
}
DBI::dbDisconnect(con)

## The database refuses a missing key that only a join or a product reads: the
## message names the variable, whatever its name.
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(x = c(1, 2, 4), k = c(1, 1, NA))
    names(d)[2L] <- "it's \"k\""
    DBI::dbWriteTable(con, "d", d)
    D <- design_matrix(~ x, con, table = "d")
    for (fuse in c(FALSE, TRUE)) {
        run <- function() {
            g <- design_groups(D, names(d)[2L], lazy = TRUE)
            crossprod(D - g %*% design_statistic(D, "mean", by = g))
        }
        expect_error(if (fuse) design_fuse(a = run()) else run(), "variable `it's \"k\"` has missing values", fixed = TRUE)
    }
})

## base functions read the values of a statistic that a join has not used
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    DBI::dbWriteTable(con, "cars", mtcars)
    D <- design_matrix(~ wt + am, con, table = "cars")
    s <- design_statistic(D, "mean", by = design_groups(D, "cyl", lazy = TRUE))
    expect_inherits(s, "xtx_group_stat")
    M <- as.matrix(s)
    expect_identical(cbind(s, 1), cbind(M, 1))
    expect_identical(cbind(a = 1:3, s, s), cbind(a = 1:3, M, M))
    expect_identical(rbind(s, 1), rbind(M, 1))
    expect_identical(mean(s), mean(M))
    expect_identical(is.na(s), is.na(M))
    expect_false(anyNA(s))
    block <- design_fuse({
        s <- design_statistic(D, "mean", by = design_groups(D, "cyl"))
        cbind(s, 1)
    })
    expect_equal(block, cbind(M, 1))
    DBI::dbDisconnect(con, shutdown = TRUE)
}
