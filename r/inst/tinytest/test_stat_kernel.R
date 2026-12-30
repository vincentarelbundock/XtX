if (!at_home()) exit_file("at home only: not run on CRAN")
## Compare the local kernel with group-wise reductions on replicated rows.
library(XtX)
kernel <- XtX:::xtx_group_stat_kernel
set.seed(270)
n <- 300L
codes <- sample.int(17L, n, replace = TRUE)
w <- sample(0:4, n, replace = TRUE)
x <- cbind(a = rnorm(n), b = sample(1:6, n, replace = TRUE), c = codes)
ref <- function(v, stat, weights) {
    vapply(seq_len(19L), function(k) {
        z <- v[codes == k]
        if (!is.null(weights)) z <- rep(z, weights[codes == k])
        if (stat == "nobs") return(sum(!is.na(z)))
        if (!length(z) || anyNA(z)) return(NA_real_)
        if (stat == "varying") return(as.numeric(min(z) != max(z)))
        if (stat %in% c("var", "sd") && any(!is.finite(z))) return(NA_real_)
        switch(stat, min = min(z), max = max(z), sd = stats::sd(z), var = stats::var(z))
    }, 0)
}
for (v in list(x, x > 0, matrix(as.integer(x), nrow = n), replace(x, 1:4, c(NA, NaN, Inf, -Inf)))) {
    for (stat in c("nobs", "varying", "min", "max", "var", "sd")) {
        expected <- apply(v, 2L, ref, stat = stat, weights = NULL)
        expect_equal(kernel(v, codes, 19L, stat), unname(expected))
        if (stat %in% c("var", "sd")) {
            weighted <- apply(v, 2L, ref, stat = stat, weights = w)
            expect_equal(kernel(v, codes, 19L, stat, w), unname(weighted))
        }
    }
}
expect_equal(kernel(c(1e16, 1e16 + 2), NULL, 1L, "var"), matrix(2))
expect_equal(kernel(c(NA, Inf, 4, 6), NULL, 1L, "var", c(0, 0, 2, 1)), matrix(4 / 3))
expect_equal(kernel(numeric(), integer(), 2L, "min"), matrix(NA_real_, 2L))
expect_equal(kernel(numeric(), integer(), 0L, "nobs"), matrix(0, 0L, 1L))
expect_error(kernel(1:2, c(1L, NA_integer_), 1L, "max"), "group index")
expect_error(kernel(1:2, 1:2, 1L, "sd"), "group index")
expect_error(kernel(1:2, NULL, 1L, "sd", 1), "weight dimensions")
