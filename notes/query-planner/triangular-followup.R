## R_LIBS=.../closed4/lib OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE \
## Rscript triangular-followup.R .../reuse2/lib/XtX/libs/XtX.so
## Load both sets of registered routines in a single process. Same inputs,
## same BLAS, no setup or R-side caching changes between timings.
library(XtX)
args <- commandArgs(trailingOnly = TRUE)
other <- dyn.load(args[1], local = TRUE, now = TRUE)
old <- getDLLRegisteredRoutines(other)$.Call$xtx_factor_diagonal
new <- XtX:::C_xtx_factor_diagonal
stopifnot(!identical(old$dll[["path"]], new$dll[["path"]]), old$numParameters == new$numParameters)
set.seed(327)
n <- 100000L
d <- data.frame(g = factor(sample.int(100, n, TRUE)), x = rnorm(n), y = rnorm(n))
cat("formula,p,workers,round,order,before_ms,after_ms\n")
for (f in list(~ (x + y)*g, ~ 0 + g + g:x + g:y, ~ x + y)) {
    D <- design_matrix(f, d)
    U <- chol(crossprod(D))
    for (t in c(1L, 4L)) {
        run <- function(fun) .Call(fun, D, U, NULL, t, FALSE)
        a <- run(old)
        b <- run(new)
        stopifnot(isTRUE(all.equal(a, b, tolerance = 1e-11)),
                  isTRUE(all.equal(sum(b), as.double(ncol(D)))))
        reps <- if (ncol(D) < 10L) 20 else 1
        bench <- function(fun) {
            start <- Sys.time()
            for (j in seq_len(reps)) invisible(run(fun))
            as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000 / reps
        }
        for (i in 1:20) {
            if (i %% 2) {
                x <- bench(old)
                y <- bench(new)
            } else {
                y <- bench(new)
                x <- bench(old)
            }
            cat(deparse(f), ncol(D), t, i, if (i %% 2) "AB" else "BA", x, y, sep = ",")
            cat("\n")
        }
    }
}
