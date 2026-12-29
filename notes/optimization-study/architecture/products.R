# Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and the updated XtX library.
library(XtX)
options(xtx.threads = 1L)
set.seed(424)
run <- function(n, factor_design, weighted, reps) {
    d <- as.data.frame(matrix(rnorm(n * 10), n))
    d$g <- factor(sample.int(40L, n, replace = TRUE))
    X <- design_matrix(if (factor_design) ~ V1 * g + V2 else ~ . - g, d)
    y <- rnorm(n)
    w <- if (weighted) runif(n, .2, 1.5)
    plan <- design_prepare(X)
    keys <- if (weighted) c("xtwx", "xtwy") else c("xtx", "xty")
    raw <- function() design_products(X, y = y, w = w, outputs = keys)
    prepared <- function() design_products(plan, y = y, w = w, outputs = keys)
    wrapped <- function() design_fuse({design_products(X, y = y, w = w, outputs = keys)})
    algebra <- function() design_fuse({
        if (weighted) list(xtwx = crossprod(X, w * X), xtwy = crossprod(X, w * y))
        else list(xtx = crossprod(X), xty = crossprod(X, y))
    })
    z <- raw()
    for (f in list(prepared, wrapped, algebra))
        stopifnot(isTRUE(all.equal(z, f(), tolerance = 1e-9)))
    b <- microbenchmark::microbenchmark(raw(), prepared(), wrapped(), algebra(), times = reps)
    c(n = n, p = ncol(X), weighted = weighted, setNames(as.numeric(tapply(b$time, b$expr, median))/1e6,
                                                        levels(b$expr)))
}
print(round(do.call(rbind, lapply(c(1000L, 300000L), function(n) {
    do.call(rbind, lapply(c(FALSE, TRUE), function(f) {
        do.call(rbind, lapply(c(FALSE, TRUE), function(w) run(n, f, w, if (n < 2000L) 51L else 11L)))
    }))
})), 3))
