# Check X T and the actual factorization at two worker limits.
library(XtX)
set.seed(1201)
for (n in c(500L, 100003L)) {
    d <- data.frame(x = 2048L + sample(-3:3, n, TRUE), z = 128 + rnorm(n),
                    b = sample(c(FALSE, TRUE), n, TRUE), g = gl(4L, 1L, n))
    for (formula in list(~ x + b + z, ~ x * z * b, ~ g * z + x, ~ x * z * g)) {
        results <- lapply(c(1L, 2L), function(workers) {
            options(xtx.threads = workers)
            D <- design_matrix(formula, d)
            ctr <- XtX:::xtx_p_center(D)
            stopifnot(!is.null(ctr))
            X <- as.matrix(D)
            stopifnot(max(abs(X %*% ctr$T - as.matrix(ctr$x))) < 1e-8)
            q <- qr(D)
            list(T = ctr$T, rank = q$rank, pivot = q$pivot)
        })
        stopifnot(identical(results[[1L]], results[[2L]]))
        cat(n, deparse(formula), results[[1L]]$rank, "\n")
    }
}
