## Time the full public preparation call including any garbage collection.
## See binding.R for separate compilation and binding timings.
options(xtx.threads = 1L)
library(XtX)
logistic <- function(X, b, y) {
    mu <- plogis(as.vector(X %*% b))
    list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
}
clock <- function() as.numeric(Sys.time()) * 1000
profile <- function(X, y) {
    for (i in 0:17) {
        before <- gc.time()[3]
        t <- clock()
        step <- design_prepare(logistic, X, fixed = list(y = y))
        elapsed <- clock() - t
        gc_ms <- (gc.time()[3] - before) * 1000
        stopifnot(is.function(step))
        cat(nrow(X), i, elapsed, gc_ms, sep = "\t")
        cat("\n")
        if (i < 17L) rm(step)
    }
    result <- step(b = numeric(ncol(X)), outputs = "gradient")
    stopifnot(isTRUE(all.equal(as.numeric(result$gradient), as.numeric(crossprod(X, y - 0.5)))))
}
invisible(gc.time(TRUE))
cat("n\titeration\ttotal_ms\tgc_ms\n")
for (n in c(100L, 200000L, 5000000L)) {
    set.seed(33)
    data <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
    X <- design_matrix(~ x + f, data)
    y <- as.double(rbinom(n, 1, 0.5))
    profile(X, y)
}
