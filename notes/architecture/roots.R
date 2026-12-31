## A block with no score. Use the same code with main and the draft.
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
options(xtx.threads = threads)
message("R ", find.package("XtX"), " threads ", threads)
i <- 0:199999
d <- data.frame(x = sin(i / 17), f = factor(i %% 20L))
X <- design_matrix(~ x + f, d)
M <- as.matrix(X)
b <- seq(-0.3, 0.5, length.out = ncol(M))
want <- exp(as.vector(M %*% b))
ref <- list(total = sum(want), gram = unname(crossprod(M, M * want)))
calls <- list(
    total = function() design_fuse({sum(exp(X %*% b))}),
    gram = function() design_fuse({crossprod(X, X * exp(X %*% b))})
)
cat("revision\tlang\tthreads\tround\toutput\tms\tmax_scaled_error\n")
for (j in -1:31) {
    for (key in if (j %% 2L) names(calls) else rev(names(calls))) {
        begin <- Sys.time()
        ans <- calls[[key]]()
        elapsed <- 1000 * as.numeric(difftime(Sys.time(), begin, units = "secs"))
        err <- max(abs(ans - ref[[key]]) / (1 + abs(ref[[key]])))
        stopifnot(identical(dim(ans), dim(ref[[key]])), err < 1e-9)
        if (j > 0L) cat(paste(Sys.getenv("BUILD"), "R", threads, j, key, elapsed, err,
                              sep = "\t"), "\n", sep = "")
    }
}
