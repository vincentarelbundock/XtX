## Run against an installed build. Cold calls clear just the row partition.
library(XtX)
set.seed(121)
n <- 100000L
df <- data.frame(g = factor(sample.int(64L, n, TRUE)), h = factor(sample.int(8L, n, TRUE)),
                 x = rnorm(n), i = sample.int(4L, n, TRUE))
cat("formula,workers,patterns,direct_ms,cold_ms,cached_ms\n")
for (formula in list(~ g, ~ g + h, ~ i * g, ~ x * g)) {
    D <- design_matrix(formula, df)
    U <- chol(crossprod(D) + diag(ncol(D)))
    for (workers in c(1L, 4L)) {
        options(xtx.threads = workers, xtx.dedup = FALSE)
        run <- function() quadratic_diagonal(D, factor = U)
        ref <- run()
        elapsed <- function(mode, clear = FALSE) {
            options(xtx.dedup = mode)
            stopifnot(isTRUE(all.equal(run(), ref, tolerance = 1e-11)))
            median(replicate(3, system.time(for (i in 1:5) {
                if (clear) D$cache$groups <- NULL
                run()
            }, gcFirst = FALSE)[[3]])) * 200
        }
        direct <- elapsed(FALSE)
        cold <- elapsed("auto", TRUE)
        ## For mixed inputs supply a known partition only for the repeated integer case.
        if (identical(formula, ~ i * g)) {
            options(xtx.dedup = TRUE)
            stopifnot(isTRUE(all.equal(run(), ref, tolerance = 1e-11)))
        }
        cached <- elapsed("auto")
        cat(deparse(formula), workers, length(D$cache$groups$first), direct, cold, cached, sep = ",")
        cat("\n")
    }
}
