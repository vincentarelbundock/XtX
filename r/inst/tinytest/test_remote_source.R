if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)

## Each product of a remote design reads its source again: X'X and X'y must
## come from the same rows.
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con, "CREATE VIEW one AS SELECT 1 AS x")
DBI::dbExecute(con, "CREATE VIEW two AS SELECT random() AS x")
## (only the text of the views that the source reads)
definitions <- .Call(XtX:::C_xtx_c_sql_text, "definitions", list("SELECT * FROM \"one\""))
expect_equal(DBI::dbGetQuery(con, definitions)$name, "one")
expect_equal(nrow(design_matrix(~x, con, table = "one")), 1)
n <- 60L
DBI::dbWriteTable(con, "d", data.frame(y = seq_len(n) %% 7, x = as.double(seq_len(n)), k = rep(1:5, length.out = n)))
for (sql in c(
    "sampled AS SELECT * FROM d USING SAMPLE 50%", "tabled AS SELECT * FROM d TABLESAMPLE RESERVOIR(10 ROWS)",
    "chosen AS SELECT * FROM d WHERE random() < .5", "\"over it\" AS SELECT x FROM sampled WHERE k > 1",
    "above AS SELECT x + 1 AS x FROM \"over it\"", "keyed AS SELECT *, uuid() AS u FROM d"
)) {
    DBI::dbExecute(con, paste("CREATE VIEW", sql))
    name <- gsub("\"", "", sub(" AS .*", "", sql))
    expect_error(design_matrix(~ x, con, table = name), "each time it is read", info = name)
}
DBI::dbExecute(con, "CREATE VIEW plain AS SELECT x AS random, k AS sample, 'using sample random()' AS uuid FROM d")
expect_equal(nrow(design_matrix(~ random + sample, con, table = "plain")), n)
DBI::dbExecute(con, "CREATE TABLE stored AS SELECT * FROM sampled")
expect_inherits(design_matrix(~ x, con, table = "stored"), "xtx_remote")
D <- design_matrix(~ x, con, table = "d")
xtx <- crossprod(D)
DBI::dbExecute(con, "INSERT INTO d SELECT * FROM d LIMIT 2")
expect_error(crossprod(D, "y"), "gave 62 rows, and 60 before")
expect_equal(nrow(design_matrix(~ x, con, table = "d")), n + 2)

DBI::dbDisconnect(con, shutdown = TRUE)

## The designs of Parquet files share one DuckDB, whose threads are there
## once, and nothing else: each has its own connection. (Each DuckDB numbers
## its connections: two of them would give the same number twice.)
if (requireNamespace("duckdb", quietly = TRUE)) local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    files <- file.path(tempdir(), sprintf("shared_%d.parquet", 1:6))
    for (i in seq_along(files)) {
        DBI::dbWriteTable(con, "d", data.frame(x = i * c(0.5, 1, 2), k = 1:3), overwrite = TRUE)
        DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT parquet)", files[i]))
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
    ## (the second time, the DuckDB of the first designs has stopped)
    for (i in 1:2) {
        designs <- NULL
        invisible(gc())
        designs <- lapply(files, function(f) design_matrix(~ x, f))
        ids <- vapply(designs, function(D) as.numeric(DBI::dbGetQuery(XtX:::xtx_con(D), "SELECT current_connection_id() AS id")$id), 0)
        expect_identical(anyDuplicated(ids), 0L, info = i)
    }
    for (i in seq_along(files)) {
        x <- i * c(0.5, 1, 2)
        expect_equal(unname(crossprod(designs[[i]])), crossprod(cbind(1, x)), check.attributes = FALSE)
        ## (macros and the tables of lookups are those of one connection)
        expect_equal(design_statistic(with(designs[[i]], pnorm(x)), "sum"), sum(pnorm(x)), check.attributes = FALSE)
        g <- design_groups(designs[[i]], "k")
        expect_equal(design_statistic(g %*% c(1, i, 3), "sum"), 4 + i, check.attributes = FALSE)
    }
    ## one closed: the others go on
    rm(g)
    designs[[1L]] <- NULL
    invisible(gc())
    expect_equal(nrow(designs[[1L]]), 3L)
    unlink(files)
})

# A dplyr table in a database is refused, not read whole into memory
lazy <- structure(list(), class = c("tbl_duckdb_connection", "tbl_dbi", "tbl_sql", "tbl_lazy", "tbl"))
expect_error(design_matrix(~x, lazy), "`data = con, table = .*compute.*collect")
expect_error(design_matrix(lm(mpg ~ wt, mtcars), newdata = lazy), "`newdata = con, table = .*collect")
expect_error(design_matrices(y ~ x, lazy), "`data` is a dplyr table")
