## Rscript width.R THREADS REPS, with BLAS limits set before starting R.
args <- as.integer(commandArgs(TRUE))
threads <- args[1L]
reps <- args[2L]
stopifnot(length(args) == 2L, threads %in% c(1L, 4L), reps > 0L)
options(xtx.threads = threads)
suppressPackageStartupMessages(library(XtX))
stopifnot(XtX:::design_threads() == threads)
if (nzchar(Sys.getenv("XTX_EXPECT"))) stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT")))
now <- microbenchmark::get_nanotime

## Generate one column at a time to avoid full-size index matrices.
i <- 0:19999
M <- vapply(0:511, function(j) {
    ((i * 17 + j * 31 + (i %% 13) * (j %% 19)) %% 101 - 50) / 32
}, numeric(length(i)))
Y <- vapply(0:7, function(j) {
    ((i * 13 + j * 17 + (i %% 11) * (j %% 7)) %% 67 - 33) / 16
}, numeric(length(i)))
w <- (i %% 17 - 8) / 8
J <- c(511L, 0L, 257L, 47L, 257L, 3L) + 1L
b <- seq_along(J) / 8
X <- design_matrix(M)
A <- M[, J, drop = FALSE]

measure <- function(op, fn, ref) {
    ## The dyadic inputs and all partial sums fit exactly in a double.
    warm <- fn()
    stopifnot(identical(dim(warm), dim(ref)), identical(as.double(warm), as.double(ref)))
    warm <- NULL
    invisible(gc())
    ms <- numeric(reps)
    for (k in seq_len(reps)) {
        start <- now()
        result <- fn()
        ms[k] <- (now() - start) / 1e6
        result <- NULL
    }
    ## VmHWM is the process peak through this operation, including setup.
    peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    rss <- as.integer(strsplit(peak, "[[:space:]]+")[[1L]][2L])
    cat(sprintf("%s\t%.6f\t%d\n", op, median(ms), rss))
}

cat("op\tmedian_ms\tpeak_rss_kib\n")
measure("rhs8", function() crossprod(X, Y), crossprod(M, Y))
measure("select_gram", function() {
    Z <- X[, J]
    crossprod(Z, Z * w)
}, crossprod(A, A * w))
measure("select_rhs", function() crossprod(X[, J], Y), crossprod(A, Y))
measure("select_prediction", function() X[, J] %*% b, A %*% b)
