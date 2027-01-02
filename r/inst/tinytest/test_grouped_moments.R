if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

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
    by <- Map(function(id, count) {
        design_groups(D, data.frame(id), levels = data.frame(id = seq_len(count)))
    }, codes, G)
    for (w in list(NULL, sample(c(-1, 0, 1), n, TRUE))) {
        X <- as.matrix(D)
        if (!is.null(w)) X <- X * w
        for (threads in 1:2) {
            old <- options(xtx.threads = threads)
            M <- tryCatch(design_statistic(D, "sum", by = by, weights = w), finally = options(old))
            for (j in seq_along(G)) {
                Z <- matrix(0, G[j], ncol(X))
                Z[sort(unique(codes[[j]])), ] <- rowsum(X, codes[[j]])
                expect_identical(dim(M[[j]]), dim(Z))
                expect_true(max(abs(M[[j]] - Z)) < 1e-11)
            }
        }
    }
}
