library(XtX)
library(xtx.fit)
options(xtx.threads = 1L)
arrow::set_cpu_count(1L)
args <- commandArgs(TRUE)
methods <- c("nanoarrow", "dbFetch", "record_batch")
out <- list()
for (p in if (length(args)) 29L else c(3L,29L)) {
    keys <- c("y", paste0("V", 2:(p+1L)))
    f <- reformulate(keys[-1])
    x <- design_matrix(f, "wide.parquet", chunk_size = 100000L)
    con <- x$src$holder$con
    sql <- sprintf("SELECT %s FROM (%s) AS s WHERE %s",
                   paste(keys, collapse=","), x$src$select, x$filter)
    proto <- as.data.frame(setNames(rep(list(double()),length(keys)),keys))
    run <- function(method) {
        result <- switch(method,
            nanoarrow = DBI::dbSendQueryArrow(con, sql),
            dbFetch = DBI::dbSendQuery(con, sql),
            record_batch = DBI::dbSendQuery(con, sql, arrow = TRUE))
        on.exit(DBI::dbClearResult(result))
        if (method == "nanoarrow") {
            stream <- DBI::dbFetchArrow(result, chunk_size = 100000L)
            on.exit(stream$release(), add = TRUE, after = FALSE)
            schema <- stream$get_schema()
            read <- function(i) as.data.frame(stream$get_next(schema))
        } else if (method == "dbFetch") {
            read <- function(i) DBI::dbFetch(result, n = 100000L)
        } else {
            stream <- duckdb::duckdb_fetch_record_batch(result, chunk_size = 100000L)
            read <- function(i) as.data.frame(stream$read_next_batch())
        }
        z <- design_matrix(f, read, n_chunks = 10L, prototype = proto)
        fit <- optimize_xtx(z, "y", method = "reduce")
        stopifnot(fit$passes == 1L, fit$nobs == 1e6)
        fit
    }
    if (length(args)) {
        print(system.time(fit <- run(args[1])))
        print(grep("VmHWM", readLines("/proc/self/status"), value = TRUE))
    } else {
        set.seed(813)
        ref <- run("nanoarrow")
        for (mode in methods[-1]) invisible(run(mode))
        for (i in 1:5) for (method in sample(methods)) {
            gc()
            t <- system.time(z <- run(method))[[3]]
            err <- max(abs(coef(z)-coef(ref)))
            cov_err <- max(abs(vcov(z)-vcov(ref)))
            stopifnot(err < 1e-9, cov_err < 1e-9)
            out[[length(out)+1L]] <- data.frame(p,method,i,ms=t*1000,err,cov_err)
        }
    }
}
if (!length(args)) {
    tab <- do.call(rbind,out)
    print(aggregate(ms ~ p + method, tab, median))
    write.csv(tab,"fetch.csv",row.names=FALSE)
}
