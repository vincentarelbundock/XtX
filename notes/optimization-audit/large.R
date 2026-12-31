# Run on both builds with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4.
# The optional argument names a reference file, written on the first run.
library(XtX)
set.seed(77)
path <- commandArgs(TRUE)[1L]
read <- !is.na(path) && file.exists(path)
ref <- if (read) readRDS(path) else list()
measure <- function(label, f, reps = 3L) {
    x <- f()
    if (read) {
        stopifnot(isTRUE(all.equal(x, ref[[label]], tolerance = 1e-10)))
    } else {
        ref[[label]] <<- x
    }
    tm <- replicate(5, {
        start <- proc.time()[3]
        for (i in seq_len(reps)) f()
        (proc.time()[3] - start) * 1e3 / reps
    })
    cat(label, median(tm), "\n")
}
for (n in c(6000L, 100000L)) {
    d <- as.data.frame(matrix(rnorm(n * 127L), n))
    x <- design_matrix(~ ., d)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        measure(paste("full", n, threads), function() crossprod(x))
        for (k in c(2L, 16L, 32L)) {
            cols <- x[, seq_len(k)]
            measure(paste("subset", n, threads, k), function() crossprod(cols))
        }
    }
}
n <- 400000L
d <- data.frame(x = rnorm(n), y = rnorm(n), f = factor(sample(100L, n, TRUE)))
for (sorted in c(FALSE, TRUE)) {
    if (sorted) d <- d[order(d$f), ]
    x <- design_matrix(~ x * f + y, d)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        measure(paste("interaction", sorted, threads), function() crossprod(x))
        measure(paste("response", sorted, threads), function() crossprod(x, d$y))
    }
}
options(xtx.threads = 1L)
n <- 2^18
a <- as.data.frame(matrix(rnorm(n * 15L), n))
for (m in 0:3) {
    if (m) a[[paste0("b", m)]] <- factor(sample(0:1, n, TRUE))
    x <- design_matrix(~ ., a)
    measure(paste("binary", m), function() crossprod(x))
}
if (!read && !is.na(path)) saveRDS(ref, path)
