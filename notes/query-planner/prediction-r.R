## Run after installation with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=4.
library(XtX)
set.seed(432)
prediction <- function(D) {
    V <- diag(ncol(D))
    expected <- quadratic_diagonal(D, V)
    result <- function() design_fuse({ diag(D %*% V %*% t(D)) })
    invisible(result())
    f <- tempfile()
    Rprofmem(f, threshold = 100000)
    elapsed <- system.time(v <- result())[["elapsed"]]
    Rprofmem(NULL)
    largest <- max(as.numeric(sub(" .*", "", grep("^[0-9]", readLines(f), value = TRUE))))
    unlink(f)
    stopifnot(isTRUE(all.equal(v, expected)))
    data.frame(n = nrow(D), p = ncol(D), elapsed, largest, error = max(abs(v - expected)))
}
n <- 100000L
options(xtx.threads = 1L)
print(prediction(design_matrix(cbind(z = 1, x = sin(seq_len(n))))))
print(prediction(design_matrix(~ x * g, data.frame(x = sin(seq_len(n)), g = factor(seq_len(n) %% 5)))))

## Compare two ways to supply a single response to a mixed-design cross-product.
probe <- function(n, ng, threads) {
    options(xtx.threads = threads)
    df <- data.frame(x = rnorm(n), g = factor(seq_len(n) %% ng),
                     i = sample(1:8, n, TRUE), b = sample(c(TRUE, FALSE), n, TRUE))
    D <- design_matrix(~ x * g + i + b, df)
    j <- ncol(D)
    by_unit <- function() {
        e <- numeric(ncol(D))
        e[j] <- 1
        crossprod(D, D %*% e)
    }
    by_subset <- function() crossprod(D, as.matrix(D[, j]))
    stopifnot(isTRUE(all.equal(unname(by_unit()), unname(by_subset()))))
    timing <- function(f) {
        start <- proc.time()[[3L]]
        for (i in 1:5) f()
        (proc.time()[[3L]] - start) * 200
    }
    times <- replicate(7, if (sample(c(TRUE, FALSE), 1)) c(timing(by_unit), timing(by_subset))
                         else rev(c(timing(by_subset), timing(by_unit))))
    data.frame(n, p = ncol(D), threads, unit_ms = median(times[1L, ]), subset_ms = median(times[2L, ]))
}
for (t in c(1L, 4L)) for (k in c(5L, 50L, 250L)) print(probe(n, k, t))
