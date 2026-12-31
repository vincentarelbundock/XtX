## Run from repository root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=4.
## Both expressions use the same installed build. Returning M forces the
## retained-product route and still contracts only the final diagonal.
library(XtX)
set.seed(1458)
probe <- function(D, type, threads) {
    options(xtx.threads = threads)
    p <- ncol(D)
    V <- matrix(rnorm(p * p), p)
    private <- function() design_fuse({diag(D %*% V %*% t(D))})
    retained <- function() design_fuse({
        M <- D %*% V
        list(diag(M %*% t(D)), M)
    })[[1L]]
    a <- private()
    b <- retained()
    stopifnot(isTRUE(all.equal(a, b)))
    largest <- function(f) {
        log <- tempfile()
        on.exit(unlink(log))
        Rprofmem(log, threshold = 16384)
        tryCatch(invisible(f()), finally = Rprofmem(NULL))
        sizes <- grep("^[0-9]", readLines(log), value = TRUE)
        max(0, as.numeric(sub(" .*", "", sizes)))
    }
    timer <- function(f) {
        invisible(gc())
        start <- proc.time()[[3L]]
        for (j in seq_len(3L)) f()
        (proc.time()[[3L]] - start) * 1000 / 3
    }
    f <- list(private, retained)
    tm <- replicate(7L, {
        order <- sample.int(2L)
        vapply(f[order], timer, 0)[order]
    })
    data.frame(type, threads, n = nrow(D), p,
        private_ms = median(tm[1L, ]), retained_ms = median(tm[2L, ]),
        private_largest_bytes = largest(private),
        retained_largest_bytes = largest(retained),
        max_abs_error = max(abs(a - b)))
}
run <- function() {
    n <- 100003L
    results <- list()
    for (p in c(16L, 64L)) {
        dense <- design_matrix(matrix(rnorm(n * p), n))
        mixed <- design_matrix(~ x * g, data.frame(x = rnorm(n), g = factor(seq_len(n) %% (p / 2L))))
        for (t in c(1L, 4L)) {
            results <- c(results, list(probe(dense, "dense", t), probe(mixed, "mixed", t)))
        }
    }
    do.call(rbind, results)
}
write.csv(run(), "notes/query-planner/stream-r.csv", row.names = FALSE)

## The structured product can require repeated setup for a wide V.
set.seed(107)
n <- 4000L
mixed <- design_matrix(~ x * g, data.frame(x = rnorm(n), g = factor(seq_len(n) %% 256L)))
write.csv(rbind(probe(mixed, "mixed", 1L), probe(mixed, "mixed", 4L)),
          "notes/query-planner/stream-r-wide.csv", row.names = FALSE)
