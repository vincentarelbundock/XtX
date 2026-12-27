# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark.R results.csv
library(XtX)
library(microbenchmark)
options(xtx.threads = 1L)

allocated <- function(f) {
    path <- tempfile()
    on.exit(unlink(path))
    Rprofmem(path)
    tryCatch(for (i in seq_len(10L)) f(), finally = Rprofmem(NULL))
    sizes <- suppressWarnings(as.numeric(sub(" .*", "", readLines(path))))
    sum(sizes, na.rm = TRUE) / 10
}

profile_panel <- function(p) {
    set.seed(42)
    n <- 100000L
    d <- as.data.frame(matrix(rnorm(n * (p - 1L)), n))
    D <- design_prepare(design_matrix(reformulate(names(d)), d))
    b <- rep(.01, p)
    K <- row_kernel("logit", rbinom(n, 1, .5))
    w <- runif(n)
    signed <- w - .5
    jobs <- list(
        gradient = function() design_eval(D, b, K, outputs = c("value", "gradient")),
        information = function() design_eval(D, b, K),
        gram = function() design_eval(D, weights = w),
        signed = function() design_eval(D, weights = signed)
    )
    do.call(rbind, lapply(names(jobs), function(job) {
        f <- jobs[[job]]
        invisible(f())
        gc()
        bytes <- allocated(f)
        ms <- median(microbenchmark(f(), times = 15L)$time) / 1e6
        data.frame(n, p, job, bytes, ms)
    }))
}
out <- rbind(profile_panel(30L), profile_panel(100L))
print(out)
args <- commandArgs(TRUE)
if (length(args)) write.csv(out, args[1L], row.names = FALSE)
