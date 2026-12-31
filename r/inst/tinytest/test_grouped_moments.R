if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

# All groupings coexist. Test allocation decisions without making large tables.
fits <- function(D, G) .Call(XtX:::C_xtx_gsum_fits, D, G)
d <- data.frame(f = factor(1:127))
for (k in 61:62) {
    D <- design_matrix(~f, d, contrasts.arg = list(f = diag(127)[, seq_len(k)]))
    # Q = 128, so each group costs 1024 bytes, regardless of k.
    expect_true(fits(D, c(131072L, 131072L)))
    expect_false(fits(D, c(131072L, 131073L)))
    expect_false(fits(D, 262145L))
}
expect_true(fits(design_matrix(~f, d), 262145L))

# Empty groups, several groupings, multiple numeric products, logical data,
# dropped and repeated contrast entries, and cancellation in populated cells.
set.seed(9824)
n <- 6000L
d <- data.frame(
    f = factor(sample(5L, n, TRUE)), a = factor(sample(4L, n, TRUE)),
    x = rnorm(n), b = sample(c(TRUE, FALSE), n, TRUE)
)
ca <- list(f = cbind(0, c(-1, 2, 3, 0, 0), c(1, 0, 1, 0, 1)), a = contr.sum(4))
G <- c(17L, 1027L)
codes <- lapply(G, function(g) sample.int(g - 1L, n, TRUE))
for (D in list(design_matrix(~f * a * poly(x, 2) + b, d, contrasts.arg = ca),
               design_matrix(~0 + f * a + x:b, d))) {
    for (w in list(NULL, sample(c(-1, 0, 1), n, TRUE))) {
        X <- as.matrix(D)
        if (!is.null(w)) X <- X * w
        for (threads in 1:2) {
            M <- .Call(XtX:::C_xtx_fe_struct_gsum, D, w, codes, G, threads)
            for (j in seq_along(G)) {
                Z <- matrix(0, G[j], ncol(X))
                Z[sort(unique(codes[[j]])), ] <- rowsum(X, codes[[j]])
                Y <- .Call(XtX:::C_xtx_contract_gsum, D, M[[j]])
                expect_true(max(abs(Y - Z)) < 1e-11)
            }
        }
    }
}
