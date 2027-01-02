## Sums of many equal values by level: added one at a time, the errors all go
## the same way (2e-12 to 5e-12 relative here). Every route adds them in two levels.
## The exact sum of m copies of 0.1 is m * 0.1, rounded once.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)

n <- 6e5L
f <- rep_len(1:3, n)
h <- rep(1:2, each = n / 2L)
y <- rep(0.1, n)
d <- data.frame(f = factor(f), h = factor(h), x = rep_len(c(-1, 1, 2, 0.5), n), y = y)
D <- design_matrix(~ f + x, d)
E <- design_matrix(~ f + h, d)
L <- design_matrix(~ f, d)
S <- design_matrix(~ h + x, d)
by_f <- 0.1 * n / 3
by_h <- 0.1 * n / 2
by_both <- 0.1 * n / 6
G <- design_groups(D, f)
old <- options(xtx.dedup = FALSE)

routes <- function() {
    list(
        "X'y" = c(crossprod(D, y)[2L], by_f),
        "X'Y" = c(crossprod(D, cbind(y, y))[2L, 2L], by_f),
        "X'y, sorted" = c(crossprod(S, y)[2L], by_h),
        "X'WX" = c(crossprod(D, y * D)[1L, 2L], by_f),
        "X'WX, two factors" = c(crossprod(E, y * E)[2L, 4L], by_both),
        "X'WZ" = c(crossprod(L, y * S)[2L, 2L], by_both),
        "column sums" = c(colSums(y * D)[2L], by_f),
        "sums by group" = c(design_statistic(y * D, "sum", by = h)[2L, 2L], by_both),
        "sums by group, numeric" = c(design_statistic(design_matrix(~ y, d), "sum", by = f)[2L, 2L], by_f),
        "sums of a vector by group" = c(crossprod(G, y)[2L], by_f),
        "diagonal" = c(gram_diagonal(D, y)[2L], by_f),
        "operator" = c(gram_operator(D, weights = y)$mult(c(0, 1, 0, 0))[2L], by_f),
        "two designs, X'y" = c(crossprod(D + D, y)[2L], 2 * by_f),
        "two designs, X'X" = c(crossprod(D + D, y * (D + D))[1L, 2L], 4 * by_f),
        "two designs, diagonal" = c(gram_diagonal(D + D, y)[2L], 4 * by_f),
        "prepared" = c(design_prepare(function(X, b, y) {
            mu <- exp(as.vector(X %*% b))
            list(score = crossprod(X, y * mu), gram = crossprod(X, (y * mu) * X))
        }, D, fixed = list(y = y))(b = numeric(4))$gram[1L, 2L], by_f)
    )
}
for (threads in c(1, 2)) {
    options(xtx.threads = threads)
    ## Unit moments are exact across panels and worker merges.
    expect_identical(unname(colSums(E)), c(n, n/3, n/3, n/2))
    expect_identical(crossprod(E)[2L, 4L], n/6)
    grouped <- design_statistic(E, "sum", by = h)
    expect_identical(as.numeric(grouped[, 2L]), rep(n/6, 2L))
    got <- routes()
    for (r in names(got)) expect_true(abs(got[[r]][1L] / got[[r]][2L] - 1) < 1e-13, info = paste(r, threads))
}
options(old)
options(xtx.threads = NULL)
