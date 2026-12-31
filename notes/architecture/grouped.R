# One process per OMP_NUM_THREADS budget. Exclude group coding and dense checks.
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
reps <- as.integer(Sys.getenv("REPS", "16"))
stopifnot(threads %in% c(1L, 4L), reps > 0L)
options(xtx.threads = threads)
message("R ", find.package("XtX"), " threads ", threads)

i <- 0:199999
key <- i %% 2000L
d <- data.frame(x = sin(i * 0.013), f = factor((key + i %/% 2000L) %% 100L))
X <- design_matrix(~ x + f, d)
g <- design_groups(X, key)
weights <- list(plain = NULL, signed = cos(i * 0.037))
# Each contiguous block has all groups in order. Keep the dense reference small.
ref <- list(plain = matrix(0, 2000, 101), signed = matrix(0, 2000, 101))
for (j in 0:99) {
    rows <- j * 2000L + seq_len(2000L)
    M <- model.matrix(~ x + f, d[rows, ])
    ref$plain <- ref$plain + M
    ref$signed <- ref$signed + M * weights$signed[rows]
}

clock <- function() 1000 * as.numeric(Sys.time())
cat("build\tlang\tthreads\tround\tweights\tcall_ms\tchecksum\tmax_abs_error\n")
for (r in -1:reps) {
    for (key in if (r %% 2L) rev(names(weights)) else names(weights)) {
        w <- weights[[key]]
        start <- clock()
        z <- design_statistic(X, "sum", by = g, weights = w)
        ms <- clock() - start
        stopifnot(identical(dim(z), dim(ref[[key]])))
        err <- max(abs(z - ref[[key]]))
        stopifnot(is.finite(err), err < 1e-10)
        if (r > 0L) cat(paste(Sys.getenv("BUILD", "local"), "R", threads, r, key,
                              ms, sum(z^2), err, sep = "\t"), "\n", sep = "")
    }
}
