# Compare full evaluation, diagonal projection, and projection with a shared pass.
library(XtX)
clock <- microbenchmark::get_nanotime
set.seed(326)
measure <- function(n, p, workers) {
    options(xtx.threads = workers)
    X <- matrix(rnorm(n*p), n)
    D <- design_matrix(X)
    w <- runif(n, -1, 1)
    y <- rnorm(n)
    full <- function() design_fuse({
        G <- design_compute(crossprod(D, weights = w))
        list(diag(G), crossprod(D, y), colSums(D))
    })
    projected <- function() design_fuse({
        list(diag(crossprod(D, weights = w)), crossprod(D, y), colSums(D))
    })
    explicit <- function() design_fuse({
        list(gram_diagonal(D, weights = w), crossprod(D, y), colSums(D))
    })
    ref <- full()
    cases <- list(full=full, reduced=projected, fused=projected, explicit=explicit)
    elapsed <- sapply(names(cases), function(key) {
        options(xtx.graph_tiles = key != "reduced")
        f <- cases[[key]]
        stopifnot(isTRUE(all.equal(f(), ref, tolerance = 1e-8)))
        gc()
        median(replicate(7, {
            t <- clock()
            f()
            as.numeric(clock()-t)/1e6
        }))
    })
    data.frame(n, p, workers, t(elapsed))
}
workers <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
rows <- lapply(c(8,64,256), function(p) measure(20003, p, workers))
write.csv(do.call(rbind,rows),commandArgs(TRUE)[1],row.names=FALSE)
