XtXi <- vcov(fit_big) / sigma(fit_big)^2
# One function for both sides: X is the dense matrix or the design, and
# rowsum() sums the rows of either within clusters
cluster_vcov <- function(X, e, cluster, bread) {
    S <- rowsum(e * X, cluster)
    bread %*% crossprod(S) %*% bread
}

e <- residuals(fit_big)
res <- bench::mark(
    cluster_vcov(X, e, big$cl, XtXi),
    cluster_vcov(DX, e, big$cl, XtXi),
    iterations = iters(5), check = close)
# XtX: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) cluster_vcov(D, e, big$cl, XtXi), iterations = 5))
