# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4. The first run writes a reference.
library(XtX)
options(xtx.structured = FALSE, xtx.dedup = FALSE)
set.seed(13)
path <- commandArgs(TRUE)[1L]
read <- !is.na(path) && file.exists(path)
ref <- if (read) readRDS(path) else list()
measure <- function(name, f) {
    x <- f()
    if (read) stopifnot(isTRUE(all.equal(x, ref[[name]], tolerance = 1e-9)))
    else ref[[name]] <<- x
    t <- replicate(5, {
        start <- proc.time()[3]
        for (i in 1:3) f()
        (proc.time()[3] - start) * 1000 / 3
    })
    cat(name, median(t), "\n")
}
n <- 80000L
a <- as.data.frame(matrix(rnorm(n * 16), n))
a$f <- factor(c(rep(1L, 1000), sample(100, n - 1000, TRUE)))
d <- design_matrix(~ ., a)
x <- design_matrix(~ V1 * V2 + V3 + V4 + V5 + V6, a)
s <- design_matrix(~ V1 * f, a)
W <- matrix(rnorm(n * 4), n)
for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)
    measure(paste("cross", threads), function() crossprod(d, W))
    measure(paste("gram", threads), function() crossprod(d))
    measure(paste("sparse", threads), function() crossprod(s, W))
    measure(paste("product", threads), function() d %*% matrix(1, ncol(d), 4L))
    measure(paste("quad", threads), function() quadratic_diagonal(x[, 2:6], diag(5)))
}
if (!read && !is.na(path)) saveRDS(ref, path)
