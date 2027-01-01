# Run at the repo root with the build to measure first on R_LIBS.
src <- readLines("notes/optimization-study/dbreg.R")
eval(parse(text=src[seq_len(grep("^benchmark <-",src)-1)]))

compare <- function(n = 1e7, rounds = 9L) {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con))
    DBI::dbExecute(con, "SET threads=8")
    DBI::dbExecute(con, "SELECT setseed(0.42)")
    DBI::dbExecute(con, sprintf(paste(
        "CREATE TABLE d AS SELECT *, 2*x - z + random() + (worker%%11)*0.1 AS y",
        "FROM (SELECT (i%%%d)::INT AS worker, random() AS x, random() AS z FROM range(%d) t(i))"
    ), n %/% 20L, n))
    fits <- list(XtX = xtx_fit, dbreg = dbreg_fit)
    ref <- dbreg_fit(con, "iid")
    elapsed <- matrix(0, rounds, 2L, dimnames = list(NULL, names(fits)))
    set.seed(123)
    for (i in 0:rounds) for (j in sample(names(fits))) {
        gc()
        start <- proc.time()[3]
        ans <- fits[[j]](con, "iid")
        ms <- (proc.time()[3] - start) * 1000
        for (k in names(ref)) {
            stopifnot(isTRUE(all.equal(ans[[k]], ref[[k]], check.attributes = FALSE, tolerance = 1e-7)))
        }
        if (i) elapsed[i, j] <- ms
    }
    print(find.package("XtX"))
    print(elapsed)
    print(apply(elapsed, 2, median))
}
do.call(compare, as.list(as.numeric(commandArgs(TRUE))))
