# Run with one BLAS thread and four available OpenMP workers.
# The first run writes the reference to the supplied path.
library(XtX)
set.seed(11)
path <- commandArgs(TRUE)[1L]
stopifnot(!is.na(path))
n <- 250000L
a <- as.data.frame(matrix(rnorm(n * 32), n))
a$f <- factor(sample.int(20, n, TRUE))
w <- runif(n)
out <- list()
for (p in c(2, 12, 32)) for (with_factor in c(FALSE, TRUE)) {
    D <- design_matrix(~ ., a[c(1:p, if (with_factor) 33)])
    for (G in c(20L, 50000L)) {
        codes <- list(sample.int(G, n, TRUE))
        for (threads in c(1L, 4L)) {
            f <- function() .Call(XtX:::C_xtx_fe_struct_gsum, D, w, codes, G, threads)
            out[[length(out) + 1]] <- f()
            ms <- replicate(5, {
                start <- proc.time()[3]
                f()
                1000 * (proc.time()[3] - start)
            })
            cat(p, with_factor, G, threads, median(ms), "\n")
        }
    }
}
if (file.exists(path)) {
    stopifnot(isTRUE(all.equal(out, readRDS(path), tolerance = 1e-10)))
} else {
    saveRDS(out, path, compress = FALSE)
}
