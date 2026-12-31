## From the repository root with the draft installed, run
## OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 Rscript notes/architecture/ownership.R
## Each case starts from the source data. Keep compilation outside timing.
library(XtX)
options(xtx.threads = 4L)
n <- 5000000L
set.seed(33)
logistic <- function(X, b, y) {
    p <- plogis(as.vector(X %*% b))
    list(g = crossprod(X, y - p), H = crossprod(X, X * (p * (1 - p))))
}
bind <- XtX:::xtx_compile_rows(logistic, rows = "y")
fixed <- XtX:::xtx_compile_rows(logistic, fixed = "y")
elapsed <- function(call) {
    start <- Sys.time()
    force(call)
    1000 * as.numeric(difftime(Sys.time(), start, units = "secs"))
}
measure <- function(d, validate) {
    y <- rnorm(n)
    for (i in 0:7) {
        invisible(gc())
        construction <- elapsed(X <- design_matrix(~ x + f, d))
        validation <- if (validate) elapsed(stopifnot(XtX:::xtx_struct_ok(X))) else 0
        first <- elapsed(step <- bind(X))
        again <- median(replicate(31, elapsed(bind(X))))
        response <- elapsed(fixed(X, fixed = list(y = y)))
        cat(paste(validate, i, construction, validation, first, again, response,
                  construction + validation + first, sep = "\t"), "\n", sep = "")
        rm(X, step)
    }
}
cat("validated\titeration\tconstruction_ms\tvalidation_ms\tbind_ms\trebind_ms\tfixed_ms\ttotal_ms\n")
f <- factor(rep(1:100, n / 100L))
measure(data.frame(x = rnorm(n), f = f), FALSE)
measure(data.frame(x = seq_len(n), f = f), TRUE)
