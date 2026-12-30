# A remote design keeps its data: the file or table that it was made on, not
# another one that takes the name later. It leaves the user's transaction alone.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

run <- function(con, ...) for (sql in c(...)) DBI::dbExecute(con, sql)
total <- function(D) unname(colSums(D)["x"])

## ---- files ----
con <- test_con()
folders <- file.path(tempfile("identity"), c("here", "there"))
for (f in folders) dir.create(f, recursive = TRUE)
write <- function(values, ...) {
    run(con, sprintf("COPY (SELECT unnest([%s])::DOUBLE AS x) TO '%s' (FORMAT parquet)", toString(values), file.path(...)))
}
write(1:3, folders[1L], "d.parquet")
write(1001:1003, folders[2L], "d.parquet")
write(1:3, folders[1L], "x[1].parquet")
write(4:6, folders[1L], "x1.parquet")
old <- setwd(folders[1L])
D <- design_matrix(~x, "d.parquet")
P <- design_matrix(~x, "d*.parquet")
X <- design_matrix(~x, "x[1].parquet")
both <- design_matrix(~x, c("d.parquet", "x1.parquet"))
expect_true(any(grepl("source: parquet d.parquet", capture.output(print(D)), fixed = TRUE)))
setwd(folders[2L])
expect_equal(total(D), 6)
expect_equal(total(P), 6)
expect_equal(total(X), 6)
expect_equal(total(both), 21)
setwd(old)
full <- XtX:::xtx_full_paths
remote <- c("s3://b/*.parquet", "https://h/f.parquet", "/no/such/*.parquet", "C:/no/*.parquet", "~/no/such.parquet")
expect_identical(full(remote), remote)

## ---- tables ----
## (DuckDB looks up the names in the text of a view again at each query)
run(con, "CREATE TABLE d AS SELECT unnest([1, 2, 3])::DOUBLE AS x", "CREATE VIEW vd AS SELECT * FROM d", "CREATE SCHEMA s1")
D <- design_matrix(~x, con, table = "d")
V <- design_matrix(~x, con, table = "vd")
Q <- design_matrix(~ poly(x, 2), con, table = "d")
expect_true(D$src$rowid)
expect_false(V$src$rowid)
run(con, "CREATE TEMP TABLE d AS SELECT unnest([100, 200])::DOUBLE AS x")
expect_equal(total(D), 6)
expect_equal(total(design_matrix(~x, con, table = "d")), 300)
run(con, "DROP TABLE temp.d", "CREATE TABLE s1.d AS SELECT 7::DOUBLE AS x", "USE s1")
expect_equal(total(D), 6)
expect_equal(total(design_matrix(~x, con, table = "d")), 7)
expect_equal(total(design_matrix(~x, con, table = DBI::Id("main", "d"))), 6)
run(con, "USE main")
expect_error(design_matrix(~x, con, table = "none"), "none")

## DuckDB reads "d" in the text of a view or a query as the temporary table
## made later: an error, also through a second view, and not for a column of
## that name, another schema or a name in three parts.
run(con, "CREATE OR REPLACE TABLE s1.d AS SELECT 7::DOUBLE AS x", "CREATE VIEW vv AS SELECT x + 1 AS x FROM main.vd",
    "CREATE VIEW vs AS SELECT x FROM s1.d", "CREATE TABLE x AS SELECT 1 AS a", 'CREATE VIEW "v D" AS SELECT "D".x FROM "D"')
sources <- list("vd", "vv", "v D", DBI::SQL("(SELECT x FROM x AS o JOIN x AS p ON o.a = p.a, d WHERE x > 1)"), "vs", DBI::SQL(sprintf("(SELECT x FROM %s)", D$src$base_table)))
designs <- lapply(sources, function(t) design_matrix(~x, con, table = t))
right <- c(6, 9, 6, 5, 7, 6)
totals <- function() vapply(designs, function(D) tryCatch(total(D), error = function(e) if (grepl("names these tables: ([^.]*, )?d[,.].*make the design again", conditionMessage(e))) NA else -1), 0)
expect_equal(totals(), right)
run(con, "USE s1") # (the text of a query, and not that of a view, names another table then)
expect_equal(totals(), c(6, 9, 6, NA, 7, 6))
run(con, "USE main")
expect_equal(totals(), right)
run(con, "CREATE TEMP TABLE x AS SELECT 5 AS a", "CREATE TEMP TABLE other AS SELECT 5 AS a", "DROP TABLE temp.x")
expect_equal(totals(), right)
for (kind in c("TABLE", "VIEW")) {
    run(con, sprintf("CREATE TEMP %s d AS SELECT 100::DOUBLE AS x", kind))
    expect_equal(totals(), c(NA, NA, NA, NA, 7, 6), info = kind)
    over <- design_matrix(~x, con, table = "vd") # (made on the temporary one)
    expect_equal(total(over), 100)
    run(con, sprintf("DROP %s temp.d", kind))
    expect_equal(totals(), right, info = kind)
    expect_error(total(over), "make the design again")
}
rm(designs, over)
run(con, "DROP VIEW vv", "DROP VIEW vs", 'DROP VIEW "v D"', "DROP TABLE x", "DROP TABLE s1.d")

## The name found is the one that DuckDB reads, for each of these layouts.
layout <- DBI::dbConnect(duckdb::duckdb())
run(layout, "ATTACH ':memory:' AS db2", "CREATE SCHEMA s1", "CREATE SCHEMA db2.s1", 'CREATE SCHEMA "S ""1"')
places <- c("memory.main", "memory.s1", 'memory."S ""1"', "db2.main", "db2.s1")
names <- list("d", c("main", "d"), c("s1", "d"), c("db2", "d"), c("temp", "d"), c("memory", "d"),
              c("MEMORY", "S1", "D"), c("db2", "s1", "d"), c('S "1', "d"))
paths <- c("USE memory.main", "USE memory.s1", 'USE memory."S ""1"', "USE db2.main", "USE db2.s1",
           "SET search_path = 's1,main'")
read <- function(name) {
    tryCatch(DBI::dbGetQuery(layout, sprintf("SELECT v FROM %s", name))$v, error = function(e) "none")
}
set.seed(1)
wrong <- found <- 0
for (i in 1:40) {
    run(layout, "USE memory.main", sprintf("DROP TABLE IF EXISTS %s.d", places), "DROP TABLE IF EXISTS temp.d")
    for (p in places[runif(5) < 0.5]) run(layout, sprintf("CREATE TABLE %s.d AS SELECT '%s' AS v", p, p))
    if (runif(1) < 0.3) run(layout, "CREATE TEMP TABLE d AS SELECT 'temp' AS v")
    run(layout, sample(paths, 1L))
    for (nm in names) {
        at <- XtX:::xtx_find_table(layout, if (length(nm) == 1L) nm else do.call(DBI::Id, as.list(nm)))
        if (is.null(at)) next
        found <- found + 1
        wrong <- wrong + !identical(read(at$table), read(paste(DBI::dbQuoteIdentifier(layout, nm), collapse = ".")))
    }
}
expect_equal(wrong, 0)
expect_true(found > 100)
DBI::dbDisconnect(layout)

## ---- the user's transaction ----
## A view has no row numbers; asking for them would end the transaction.
DBI::dbBegin(con)
run(con, "CREATE TABLE mine AS SELECT 1 AS a")
W <- design_matrix(~ poly(x, 2), con, table = "vd")
expect_equal(unname(crossprod(W)), unname(crossprod(model.matrix(~ poly(x, 2), data.frame(x = c(1, 2, 3))))))
DBI::dbCommit(con)
expect_true(DBI::dbExistsTable(con, "mine"))

## A rollback takes back the macros made in the transaction.
x <- c(1, 2, 3)
used <- function() c(sum(with(D, pnorm(x))), sum(with(D, expm1(x))), sum(with(D, round(x / 7, 2))))
right <- c(sum(pnorm(x)), sum(expm1(x)), sum(round(x / 7, 2)))
DBI::dbBegin(con)
expect_equal(used(), right)
DBI::dbRollback(con)
expect_equal(used(), right)
DBI::dbBegin(con)
expect_equal(used(), right)
DBI::dbCommit(con)
expect_equal(used(), right)

## A temporary table that hides one table of a view, in place of one that
## hid another: as many as before.
run(con, "CREATE TABLE one AS SELECT 1.0 AS x FROM range(5)")
run(con, "CREATE TABLE two AS SELECT 2.0 AS x FROM range(5)")
run(con, "CREATE VIEW pair AS SELECT one.x AS x, two.x AS z FROM one, two")
run(con, "CREATE TEMP TABLE one AS SELECT 10.0 AS x FROM range(5)")
B <- design_matrix(~ x + z, con, table = "pair")
expect_equal(unname(colSums(B)), c(25, 250, 50))
run(con, "DROP TABLE temp.one")
run(con, "CREATE TEMP TABLE two AS SELECT 20.0 AS x FROM range(5)")
expect_error(colSums(B), "make the design again")
run(con, "DROP TABLE temp.two")
run(con, "CREATE TEMP TABLE one AS SELECT 10.0 AS x FROM range(5)")
expect_equal(unname(colSums(B)), c(25, 250, 50))
run(con, "DROP TABLE temp.one")

## ---- a filtered design ----
## rank() has no SQL: its values are stored next to the rows of the filter.
b <- c(-3, 2)
S <- D[D %*% b > 0, ]
expect_equal(sum(with(S, rank(x))), 3)
expect_equal(as.vector(crossprod(S, with(S, rank(x)))), c(3, 8))

## ---- lookup tables of other databases ----
if (requireNamespace("RSQLite", quietly = TRUE)) {
    lite <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    DBI::dbWriteTable(lite, "d", data.frame(x = c(1, 2, 3), g = c("a", "b", "a")))
    for (i in 1:3) {
        S <- design_matrix(~x, lite, table = "d")
        g <- design_groups(S, "g")
        expect_equal(sum(g %*% c(10, 1)), 21)
        rm(S, g)
        gc()
    }
    S <- design_matrix(~x, lite, table = "d")
    expect_equal(nrow(DBI::dbGetQuery(lite, "SELECT name FROM sqlite_temp_master")), 0)
    expect_error(with(S, pnorm(x)), "needs a DuckDB connection")
    y <- with(S, x * 2, compute = "twice")
    expect_equal(DBI::dbReadTable(lite, "twice")$x, c(1, 2, 3))
    expect_error(with(S, x * 3, compute = "twice"), "already exists")
    DBI::dbDisconnect(lite)
}
