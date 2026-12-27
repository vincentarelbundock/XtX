## Prototype an arbitrary state merge using the current public reducer.
library(XtX)
set.seed(143)
n <- 1000000L
d <- data.frame(x = rnorm(n) + 1e9)
reference <- var(d$x)
summary_chunk <- function(D, x) {
    m <- mean(x)
    c(n = length(x), mean = m, m2 = sum((x-m)^2))
}
combine <- function(a, b) {
    n <- a[[1]] + b[[1]]
    delta <- b[[2]] - a[[2]]
    c(n = n, mean = a[[2]] + delta * b[[1]]/n,
      m2 = a[[3]] + b[[3]] + delta^2 * a[[1]] * b[[1]]/n)
}
fold <- function(X, FUN, ..., merge) {
    started <- FALSE
    total <- NULL
    design_reduce(X, function(D, ...) {
        part <- FUN(D, ...)
        total <<- if (started) merge(total, part) else part
        started <<- TRUE
        0
    }, ...)
    total
}
raw <- function(D, x) c(length(x), sum(x), sum(x*x))
for (batches in c(1,10,100)) {
    size <- n %/% batches
    reader <- function(i) d[(i-1)*size + seq_len(size),,drop=FALSE]
    X <- design_matrix(~1, reader, n_chunks = batches, prototype = d[1,,drop=FALSE])
    a <- design_reduce(X, raw, "x")
    b <- fold(X, summary_chunk, "x", merge=combine)
    variance <- b[[3]] / (b[[1]]-1)
    print(c(batches=batches, raw=(a[3]-a[2]^2/a[1])/(a[1]-1),
            merged=variance, reference=reference, error=abs(variance-reference)))
    stopifnot(abs(variance-reference)<1e-7)
}
