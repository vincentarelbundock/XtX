# Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 against the installed package.
library(XtX)
options(xtx.threads = 1)
set.seed(41)
compare <- function(a, b, reps) {
    stopifnot(isTRUE(all.equal(a(), b(), check.attributes = FALSE, tolerance = 1e-10)))
    time <- function(f) {
        s <- proc.time()[3]
        for (i in seq_len(reps)) f()
        (proc.time()[3] - s) * 1000 / reps
    }
    timings <- sapply(1:7, function(i) {
        if (i %% 2) c(time(a), time(b)) else rev(c(time(b), time(a)))
    })
    apply(timings, 1, median)
}

cat("Grouped product, columns, rows per group, row ms, partition ms\n")
for (p in c(4L, 16L, 48L)) for (size in c(2048L, 8000L)) {
    n <- size * 4L
    x <- design_matrix(~ ., as.data.frame(matrix(rnorm(n * (p - 1)), n)))
    codes <- sample(rep(1:4, each = size))
    t <- compare(function() XtX:::xtx_gram_sel(x, codes = codes, G = 4L),
                 function() XtX:::xtx_gram_groups_loop(x, NULL, NULL, NULL, codes, 4L), 5L)
    cat(p, size, t, "\n")
}

cat("Subset, columns, rows, selected width, selected ms, full ms, selects directly\n")
for (p in c(63L, 64L, 128L)) for (n in c(256L, 4096L)) {
    x <- design_matrix(~ ., as.data.frame(matrix(rnorm(n * (p - 1)), n)))
    for (k in c(2L, 16L)) {
        cols <- seq_len(k)
        t <- compare(function() XtX:::xtx_gram_sel(x, cx = cols, cy = cols),
                     function() XtX:::xtx_gram(x)[cols, cols, drop = FALSE], 10L)
        cat(p, n, k, t, XtX:::xtx_sel_pays(x, NULL, k, k), "\n")
    }
}
