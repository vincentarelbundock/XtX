if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)

con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
D <- design_matrix(~ wt + am, con, table = "cars")
ref <- rowsum(model.matrix(~ wt + am, mtcars), mtcars$cyl)
log <- new.env()
old <- options(xtx.sql_log = log)
z <- design_fuse({
    g <- design_groups(D, "cyl")
    s <- crossprod(g, D)
    list(scores = s, gram = crossprod(s), again = crossprod(s, s), G = g$G)
})
## Each of the three reductions now sends its own statement.
expect_equal(length(log$sql), 3L)
expect_equal(z$scores, ref)
expect_equal(z$gram, crossprod(ref))
expect_equal(z$again, z$gram)
expect_equal(z$G, nrow(ref))

## Without a request for the scores, the database returns only the Gram.
log$sql <- NULL
q <- design_fuse({
    s <- crossprod(design_groups(D, "cyl"), D)
    crossprod(s, s)
})
expect_equal(length(log$sql), 1L)
expect_true(grepl("COUNT(*) AS n FROM", log$sql[[1L]], fixed = TRUE))
expect_equal(q, z$gram)
options(old)
DBI::dbDisconnect(con)
