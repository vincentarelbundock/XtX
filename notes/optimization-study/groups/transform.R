## Compare algebra on the same table with and without proof of key identity.
library(XtX)
run <- function(n = 1000000L, groups = 50000L, reps = 5L) {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con))
    DBI::dbExecute(con, "SET threads=4")
    DBI::dbExecute(con, sprintf(paste(
        "CREATE TABLE panel AS SELECT i %% %d AS worker,",
        "sin(i) AS x, cos(i) AS y FROM range(%d) t(i)"), groups, n))
    D <- design_matrix(~ 0 + x + y, con, table = "panel")
    g <- design_groups(D, "worker")
    h <- design_groups(D, "worker")
    fit <- function(k, varying) design_fuse({
        M <- design_statistic(D, "mean", by = g)
        if (varying) {
            design_statistic(2 * (g %*% M), "varying", by = k)
        } else {
            S <- design_statistic(D, "sd", by = k)
            crossprod((D - g %*% M) / (k %*% S))
        }
    })
    set.seed(31)
    for (varying in c(FALSE, TRUE)) {
        cases <- list(independent = h, reused = g)
        elapsed <- matrix(0, reps, 2L, dimnames = list(NULL, names(cases)))
        ref <- fit(h, varying)
        for (i in 0:reps) for (key in sample(names(cases))) {
            gc()
            t0 <- proc.time()[3L]
            ans <- fit(cases[[key]], varying)
            if (i) elapsed[i, key] <- 1000 * (proc.time()[3L] - t0)
            stopifnot(isTRUE(all.equal(ans, ref, tolerance = 1e-7)))
        }
        cat(if (varying) "variation" else "standardization", "in milliseconds\n")
        print(elapsed)
        print(apply(elapsed, 2L, median))
    }
}
run()
