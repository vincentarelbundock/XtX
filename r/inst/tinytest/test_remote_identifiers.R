if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("DBI", quietly = TRUE)) exit_file("DBI is not installed")
library(XtX)

## A plain table path is qualified, but a dot in a DBI::Id component is literal.
db <- structure(
    list(dialect = "postgres", state = list(cols = character(), kinds = "")),
    class = "xtx_db"
)
reference <- function(x) XtX:::xtx_db_sql(db, paste("SELECT * FROM", XtX:::xtx_db_table(db, x)))
expect_identical(reference("MySchema.MyTable"), 'SELECT * FROM "MySchema"."MyTable"')
expect_identical(reference(DBI::Id(table = "a.b")), 'SELECT * FROM "a.b"')
expect_identical(
    reference(DBI::Id(schema = 'a.b', table = 'X"Y.Z')),
    'SELECT * FROM "a.b"."X""Y.Z"'
)

if (requireNamespace("RSQLite", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    for (table in c("b", "c")) {
        DBI::dbWriteTable(con, table, data.frame(x = c(2, 2)))
        DBI::dbExecute(con, sprintf("CREATE TEMP TABLE %s AS SELECT 3.0 AS x UNION ALL SELECT 3.0", table))
        tmp <- design_matrix(~ 0 + x, con, table = table)
        main <- design_matrix(~ 0 + x, con, table = DBI::Id(schema = "main", table = table))
        expect_equal(crossprod(tmp)[1L, 1L], 18)
        expect_equal(crossprod(main)[1L, 1L], 8)
    }
    DBI::dbDisconnect(con)
}
