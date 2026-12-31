## One-threaded host batching, including packing and splitting.
library(XtX)
set.seed(1108)
cat("p,columns,apart_ms,batch_ms,relative_change\n")
for (p in c(8, 64, 256, 768)) for (width in c(1, 8)) {
    a <- crossprod(matrix(rnorm(p*p), p)) + diag(p, p)
    rhs <- c(list(rnorm(p)), replicate(3, matrix(rnorm(p*width), p), simplify = FALSE))
    nodes <- lapply(rhs, function(b) list(args = list(list(value = a), b)))
    separate <- function() lapply(rhs, function(b) solve(a, b))
    batch <- function() XtX:::xtx_step_solves(nodes)
    old <- separate()
    new <- batch()
    stopifnot(isTRUE(all.equal(old, new)))
    change <- max(mapply(function(x,y) sqrt(sum((x-y)^2)/sum(x^2)), old, new))
    times <- matrix(0, 7, 2)
    reps <- if (p <= 64) 50 else 1
    for (i in 1:7) for (j in if (i %% 2) 1:2 else 2:1) {
        f <- list(separate, batch)[[j]]
        start <- proc.time()[3]
        for (k in seq_len(reps)) invisible(f())
        times[i,j] <- (proc.time()[3]-start)*1000/reps
    }
    cat(p, 1+3*width, median(times[,1]), median(times[,2]), signif(change, 3), sep=",")
    cat("\n")
}
