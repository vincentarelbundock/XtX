# Run in this directory with one BLAS thread.
library(XtX)
library(microbenchmark)
options(xtx.threads = 1L)
# Snapshot of the previous public wrapper using the same native kernels.
source("legacy.R")
environment(gram_mult) <- asNamespace("XtX")
gram_mult <- compiler::cmpfun(gram_mult)
set.seed(11)
trial <- function(type, n, p = 30L) {
    w <- runif(n)
    X <- switch(type,
        matrix = matrix(rnorm(n * p), n),
        numeric = design_matrix(~ ., as.data.frame(matrix(rnorm(n * (p - 1L)), n))),
        factors = design_matrix(~ a + b + g, data.frame(
            a = gl(100, 30, n), b = gl(100, 2, n),
            g = factor(sample.int(100, n, TRUE))
        ))
    )
    P <- design_prepare(X)
    A <- gram_operator(P, w)
    measure <- function(v) {
        ref <- gram_mult(X, v, w)
        stopifnot(isTRUE(all.equal(ref, A$mult(v))),
                  isTRUE(all.equal(ref, gram_operator(X, w)$mult(v))))
        gc()
        tt <- microbenchmark(
            direct = gram_mult(X, v, w),
            lazy = gram_operator(X, w)$mult(v),
            prepared = gram_operator(P, w)$mult(v),
            reuse = A$mult(v),
            times = 31L
        )
        ms <- tapply(tt$time / 1e6, tt$expr, median)
        data.frame(type, n, p = ncol(X), directions = NCOL(v),
                   direct = ms[["direct"]], lazy = ms[["lazy"]],
                   prepared = ms[["prepared"]], reuse = ms[["reuse"]],
                   ratio = ms[["lazy"]] / ms[["direct"]])
    }
    rbind(measure(rnorm(ncol(X))), measure(matrix(rnorm(4 * ncol(X)), ncol(X))))
}
z <- do.call(rbind, lapply(c(1000L, 100000L), function(n) {
    do.call(rbind, lapply(c("matrix", "numeric", "factors"), trial, n = n))
}))
print(z)
write.csv(z, "results.csv", row.names = FALSE)
