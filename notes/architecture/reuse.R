# Launch once per build and budget with OMP_NUM_THREADS and BLAS threads set.
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
reps <- as.integer(Sys.getenv("REPS", "16"))
stopifnot(threads %in% c(1L, 4L), reps > 0L)
options(xtx.threads = threads)
message("R ", find.package("XtX"), " threads ", threads, " BLAS ", sessionInfo()$BLAS)

repeated <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    list(value = sum(exp(eta) - y * eta), gradient = crossprod(X, exp(eta) - y),
         hessian = crossprod(X, X * exp(eta)))
}
factored <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    mu <- exp(eta)
    list(value = sum(mu - y * eta), gradient = crossprod(X, mu - y),
         hessian = crossprod(X, X * mu))
}

set.seed(33)
n <- 200000L
d <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
X <- design_matrix(~ x + f, d)
y <- as.double(rpois(n, exp(0.3 * d$x)))
B <- matrix(rnorm(ncol(X) * (reps + 2L)) / 10, ncol(X))
bind <- function(fun) design_prepare(fun, X, fixed = list(y = y))
# The R block keeps the one-column predictor. as.vector() would force it
# before the graph can combine all three reductions.
calls <- list(
    prepared_repeated = bind(repeated),
    prepared_factored = bind(factored),
    block_repeated = function(b) design_fuse({
        eta <- X %*% b
        list(value = sum(exp(eta) - y * eta), gradient = crossprod(X, exp(eta) - y),
             hessian = crossprod(X, X * exp(eta)))
    }),
    block_factored = function(b) design_fuse({
        eta <- X %*% b
        mu <- exp(eta)
        list(value = sum(mu - y * eta), gradient = crossprod(X, mu - y),
             hessian = crossprod(X, X * mu))
    })
)
clock <- function() 1000 * as.numeric(Sys.time())
cat("build\tlang\tthreads\tround\tmethod\tcall_ms\tchecksum\tmax_scaled_error\n")
for (i in -1:reps) {
    b <- B[, i + 2L]
    results <- times <- list()
    for (key in if (i %% 2L) rev(names(calls)) else names(calls)) {
        f <- calls[[key]]
        start <- clock()
        z <- f(b = b)
        times[[key]] <- clock() - start
        results[[key]] <- z
    }
    ref <- factored(X, b, y)
    for (key in names(results)) {
        z <- results[[key]]
        stopifnot(identical(names(z), names(ref)), identical(dim(z$hessian), dim(ref$hessian)))
        err <- max(vapply(names(ref), function(k) {
            x <- as.vector(z[[k]])
            r <- as.vector(ref[[k]])
            stopifnot(length(x) == length(r))
            max(abs(x - r) / (1 + abs(r)))
        }, numeric(1)))
        stopifnot(is.finite(err), err < 1e-9)
        if (i > 0L) cat(paste(Sys.getenv("BUILD", "local"), "R", threads, i, key, times[[key]],
                              sum(unlist(z)^2), err, sep = "\t"), "\n", sep = "")
    }
}
