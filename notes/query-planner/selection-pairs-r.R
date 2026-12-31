## Run with an installed build and OPENBLAS_NUM_THREADS=1. Each measurement
## compares recorded pairs with an explicit full Gram in the same process.
library(XtX)
set.seed(692)
bench <- function(x, kind, workers) {
    options(xtx.threads = workers)
    p <- ncol(x)
    a <- sample.int(p, p, replace = TRUE)
    b <- sample.int(p, p, replace = TRUE)
    ij <- rbind(cbind(a, b), cbind(b, a), cbind(a, a))
    projected <- function() design_fuse({crossprod(x)[ij]})
    full <- function() design_fuse({crossprod(x)})[ij]
    stopifnot(isTRUE(all.equal(projected(), full())))
    elapsed <- function(f) {
        before <- proc.time()[[3L]]
        for (i in 1:3) f()
        (proc.time()[[3L]] - before) * 1e3 / 3
    }
    pair <- replicate(7, if (sample.int(2, 1) == 1) c(elapsed(projected), elapsed(full))
                     else rev(c(elapsed(full), elapsed(projected))))
    largest <- function(f) {
        path <- tempfile()
        on.exit(unlink(path))
        Rprofmem(path, threshold = 1024)
        tryCatch(f(), finally = Rprofmem(NULL))
        max(c(0, suppressWarnings(as.numeric(sub(" .*", "", readLines(path))))), na.rm = TRUE)
    }
    data.frame(kind, workers, n = nrow(x), p, requests = nrow(ij),
               projected_ms = median(pair[1L, ]), full_ms = median(pair[2L, ]),
               projected_max_bytes = largest(projected), full_max_bytes = largest(full))
}
cases <- list(dense = design_matrix(matrix(rnorm(64 * 1024), 64)),
              mixed = design_matrix(~ f * x + i + b,
                  data.frame(f = factor(seq_len(10003) %% 350), x = rnorm(10003),
                             i = sample.int(8, 10003, TRUE), b = rep(c(TRUE, FALSE), length.out = 10003))))
results <- lapply(names(cases), function(kind) {
    do.call(rbind, lapply(c(1L, 4L), function(t) bench(cases[[kind]], kind, t)))
})
write.csv(do.call(rbind, results), row.names = FALSE)
