## Time compilation and two bindings with the same input data.
library(XtX)
options(xtx.threads = 1L)
logistic <- function(X, b, y) {
    mu <- plogis(as.vector(X %*% b))
    list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
}
clock <- function() as.numeric(Sys.time()) * 1000
run <- function(n) {
    set.seed(33)
    d <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
    X <- design_matrix(~ x + f, d)
    y <- as.double(rbinom(n, 1, 0.5))
    for (i in 0:17) {
        start <- clock()
        bind <- design_compile(logistic, fixed = "y")
        ready <- clock()
        step <- bind(X, fixed = list(y = y))
        bound <- clock()
        another <- bind(X, fixed = list(y = y))
        end <- clock()
        stopifnot(is.function(step), is.function(another))
        cat(paste("R", n, i, ready - start, bound - ready, end - bound, sep = "\t"), "\n", sep = "")
        ## Exclude teardown of the previous snapshot from the next bind.
        if (i < 17L) rm(step, another, bind)
    }
    b <- numeric(ncol(X))
    stopifnot(identical(step(b = b), another(b = b)))
}
cat("host\tn\titeration\tcompile_ms\tbind_ms\trebind_ms\n")
for (n in c(100L, 200000L, 5000000L)) run(n)
