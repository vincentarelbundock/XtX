library(XtX)
options(xtx.threads = 1L)
set.seed(79)
X <- matrix(rnorm(32768L * 32L),32768L)
b <- seq_len(ncol(X)) / ncol(X)
peak <- function() as.double(strsplit(grep("^VmHWM:",readLines("/proc/self/status"),value=TRUE),"[[:space:]]+")[[1L]][2L])
run <- function(depth) design_fuse({
    h <- X %*% b
    for(i in seq_len(depth)) h <- h+h
    list(diag(crossprod(X)), crossprod(X, h))
})
invisible(run(1L))
before <- peak()
invisible(run(12L))
cat(before, peak(), sep=",")
cat("\n")
