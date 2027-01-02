## One fresh process per case, launched by selection.py with BLAS limits.
options(xtx.threads = 1L, xtx.implicit_contrasts = TRUE, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
stopifnot(XtX:::design_threads() == 1L, startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")))
case <- match.arg(commandArgs(TRUE), c("sql_columns", "gram3"))

memory <- function() {
    status <- readLines("/proc/self/status")
    kib <- function(key) as.numeric(strsplit(grep(key, status, value = TRUE), "[[:space:]]+")[[1L]][2L])
    c(kib("^VmRSS:"), kib("^VmHWM:"))
}

if (case == "sql_columns") {
    n <- 2048L
    p <- k <- n + 1L
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    invisible(DBI::dbExecute(con, sprintf(
        "CREATE TABLE obs AS SELECT CAST(i AS VARCHAR) AS f, i::DOUBLE AS x FROM range(%d) t(i)", n)))
    D <- design_matrix(~ 0 + f + x, con, table = "obs")
    ## Resolve the prototype and SQL contrasts before measuring selection.
    stopifnot(D$p == p, length(D$sql_terms) == 2L, inherits(D$sql_comps[[1L]]$cm[[1L]], "xtx_cmap"))
    run <- function() XtX:::xtx_design_columns(D)
} else {
    n <- 100000L
    p <- 256L
    k <- 3L
    i <- seq_len(n)
    a <- lapply(c(17L, 23L, 37L), function(j) ((i * j) %% 101L - 50L) / 32)
    ## A separate integer term should never need conversion for this product.
    D <- design_blocks(list(
        list(names = c("a", "b", "c"), values = a),
        list(names = paste0("unused", seq_len(p - k)), values = rep(list(rep.int(1L, n)), p - k))
    ), n = n)
    unused <- XtX:::xtx_vars(D)[[2L]]
    stopifnot(ncol(D) == p, is.integer(unused), identical(dim(unused), c(n, p - k)))
    take <- c(3L, 1L, 2L)
    S <- D[, take]
    run <- function() crossprod(S)
}

## Linux clear_refs value 5 resets only this process's high-water mark.
base <- gc(reset = TRUE)["Vcells", "used"]
reset <- tryCatch({
    cat("5\n", file = "/proc/self/clear_refs")
    1L
}, error = function(e) 0L, warning = function(w) 0L)
before <- memory()
result <- run()
after <- memory()
host <- 8 * (gc()["Vcells", "max used"] - base)
if (case == "sql_columns") {
    stopifnot(length(unclass(result)$sql) == k)
    invisible(DBI::dbDisconnect(con, shutdown = TRUE))
} else {
    ref <- do.call(cbind, a[take])
    stopifnot(identical(unname(result), base::crossprod(ref)))
}
cat(n, p, k, reset, before, after, after[2L] - before[2L], "Vcells", sprintf("%.0f", host), sep = "\t")
cat("\n")
