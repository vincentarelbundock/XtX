## Run against an installed copy of the checkout. Both arms use the same
## prebuilt design, number of threads, and ordinary (uncompressed) scan.
library(XtX)
benchmark <- function() {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "SET threads = 1")
    names <- paste0("y", 1:64)
    cols <- sprintf("cos(i + %d) AS %s", seq_along(names), names)
    DBI::dbExecute(con, paste("CREATE TABLE d AS SELECT sin(i) AS x,",
                              paste(cols, collapse = ", "), "FROM range(100000) t(i)"))
    D <- design_matrix(~ x, con, table = "d")
    print(packageVersion("duckdb"))
    for (k in c(8, 32, 64)) {
        ys <- names[seq_len(k)]
        sql <- XtX:::xtx_remote_cols(D, ys, "y", several = TRUE)$sql
        run <- function(extra) XtX:::xtx_sql_moments(D, sql, gram = FALSE, response_gram = extra)$xty
        ref <- crossprod(D, ys)
        for (extra in c(TRUE, FALSE)) {
            stopifnot(isTRUE(all.equal(unname(run(extra)), unname(ref))))
        }
        elapsed <- matrix(0, 5, 2)
        for (j in 1:5) {
            for (arm in if (j %% 2) 1:2 else 2:1) {
                start <- proc.time()[["elapsed"]]
                result <- run(arm == 1)
                elapsed[j, arm] <- 1000 * (proc.time()[["elapsed"]] - start)
                stopifnot(isTRUE(all.equal(unname(result), unname(ref))))
            }
        }
        cat(sprintf("K=%d, medians with Y'Y %.0f ms, without %.0f ms\n",
                    k, median(elapsed[, 1]), median(elapsed[, 2])))
    }
}
benchmark()
