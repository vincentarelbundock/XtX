if (!at_home()) exit_file("extended tests")
if (!requireNamespace("duckdb", quietly = TRUE) || !XtX:::xtx_has_nanoarrow())
    exit_file("DuckDB Arrow streaming required")
library(XtX)
local({
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(x = 1:17, y = (1:17)^2, g = rep_len(c("a","b"), 17))
    DBI::dbWriteTable(con, "dat", d)
    X <- design_matrix(~ x*g, con, table = "dat", chunk_size = 4L)
    callback <- function(D, y) {
        stopifnot(nrow(D) <= 4L)
        crossprod(D, y)
    }
    expect_error(design_reduce(X, function(D) stop("interrupt")), "interrupt")
    expect_equal(design_reduce(X, callback, "y"), crossprod(model.matrix(~ x*g, d), d$y))
    expect_equal(design_reduce(X, nrow), nrow(d))
})
