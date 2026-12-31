## Run in separate Rscript processes against the two installed packages.
library(XtX)
set.seed(327)
n <- 100000L
d <- data.frame(g = factor(sample.int(100, n, TRUE)), x = rnorm(n), y = rnorm(n))
cat("formula,p,workers,ms,trace\n")
for (f in list(~ 0 + g + g:x + g:y, ~ (x + y)*g)) {
    D <- design_matrix(f, d)
    U <- chol(crossprod(D))
    for (t in c(1L, 4L)) {
        options(xtx.threads = t)
        run <- function() quadratic_diagonal(D, factor = U)
        h <- run()
        stopifnot(isTRUE(all.equal(sum(h), as.double(ncol(D)))))
        ms <- median(replicate(7L, system.time(run(), gcFirst = FALSE)[[3]])) * 1000
        cat(deparse(f), ncol(D), t, ms, sum(h), sep = ",")
        cat("\n")
    }
}
