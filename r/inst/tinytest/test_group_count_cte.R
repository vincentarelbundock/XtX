if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
d <- data.frame(x = c(1, 2, 3, 5, NA), y = c(3, 5, 7, 12, 0),
                g = c(1, 1, 2, 2, NA), h = c(1, 2, 1, 2, NA))
DBI::dbWriteTable(con, "obs", d)
D <- design_matrix(~ 0 + x, con, table = "obs", na.action = na.omit)
log <- new.env()
old <- options(xtx.sql_log = log)
fit <- function(D) {
    g <- design_groups(D, "g")
    y <- with(D, y)
    design_fuse({
        Z <- cbind(D, y)
        W <- Z - g %*% design_statistic(Z, "mean", by = g)
        list(S = crossprod(W), groups = g$G)
    })
}
demean <- function(Z, g) apply(Z, 2, function(x) x - ave(x, g))
x <- as.matrix(d[1:4, c("x", "y")])
w <- demean(x, d$g[1:4])
a <- fit(D)
expect_identical(a$groups, 2L)
expect_equal(unname(a$S), unname(crossprod(w)))
expect_identical(length(log$sql), 1L)
expect_true(grepl("AS MATERIALIZED", log$sql, fixed = TRUE))
expect_true(grepl("SELECT COUNT(*) FROM __xtx_grp", log$sql, fixed = TRUE))
expect_false(grepl("COUNT(*) OVER ()", log$sql, fixed = TRUE))

## A subsequent grouping still reads the centered rows from its own input.
g <- design_groups(D, "g")
h <- design_groups(D, "h")
y <- with(D, y)
log$sql <- NULL
a <- design_fuse({
    Z <- cbind(D, y)
    W <- Z - g %*% design_statistic(Z, "mean", by = g)
    U <- W - h %*% design_statistic(W, "mean", by = h)
    list(S = crossprod(U), groups = c(g$G, h$G))
})
expect_equal(unname(a$S), unname(crossprod(demean(w, d$h[1:4]))))
expect_identical(as.integer(a$groups), c(2L, 2L))
expect_identical(length(log$sql), 1L)

## An opaque input expression uses the existing window count.
g <- design_groups(D, "g")
v <- with(D, DBI::SQL("random()"))
log$sql <- NULL
a <- design_fuse({
    W <- v - g %*% design_statistic(v, "mean", by = g)
    list(S = crossprod(W), groups = g$G)
})
expect_identical(a$groups, 2L)
expect_true(grepl("COUNT(*) OVER ()", log$sql, fixed = TRUE))

DBI::dbExecute(con, "UPDATE obs SET y = NULL WHERE x = 1")
a <- fit(D)
expect_identical(a$groups, 2L)
expect_true(is.na(a$S[2L, 2L]))
expect_equal(a$S[1L, 1L], unname(crossprod(w)[1L, 1L]))
DBI::dbExecute(con, "UPDATE obs SET g = NULL WHERE x = 1")
expect_error(fit(D), "group key has missing values")
DBI::dbExecute(con, "DELETE FROM obs")
empty <- design_matrix(~ 0 + x, con, table = "obs", na.action = na.omit)
a <- fit(empty)
expect_identical(a$groups, 0L)
expect_equal(unname(a$S), matrix(0, 2, 2))
## A volatile view can produce disjoint keys for the two sides of the
## left join. Counting the CTE must neither evaluate the view a third
## time nor change the old zero count when nothing matched.
DBI::dbExecute(con, "CREATE SEQUENCE tick")
DBI::dbExecute(con, paste("CREATE VIEW streamed AS SELECT nextval('tick') AS g,",
                          "i::DOUBLE AS x FROM range(4) t(i)"))
V <- design_matrix(~ 0 + x, con, table = "streamed")
g <- design_groups(V, "g")
before <- as.numeric(DBI::dbGetQuery(con, "SELECT nextval('tick')")[[1L]])
a <- design_fuse({
    W <- V - g %*% design_statistic(V, "mean", by = g)
    list(S = crossprod(W), groups = g$G)
})
expect_identical(a$groups, 0L)
expect_true(is.na(a$S[1L, 1L]))
expect_equal(as.numeric(DBI::dbGetQuery(con, "SELECT currval('tick')")[[1L]]) - before, 8)
options(old)
DBI::dbDisconnect(con)
