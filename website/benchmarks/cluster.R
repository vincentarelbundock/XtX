XtXi <- vcov(fit_big) / sigma(fit_big)^2
base_cluster_vcov <- function(X, e, cluster, bread) {
    S <- rowsum(e * X, cluster)
    bread %*% crossprod(S) %*% bread
}
fast_cluster_vcov <- function(D, e, cluster, bread) {
    S <- design_statistic(e * D, "sum", by = cluster)
    bread %*% crossprod(S) %*% bread
}

e <- residuals(fit_big)
res <- bench::mark(
    base_cluster_vcov(X, e, big$cl, XtXi),
    fast_cluster_vcov(DX, e, big$cl, XtXi),
    iterations = iters(5), check = close)
# xtx: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) fast_cluster_vcov(D, e, big$cl, XtXi), iterations = 5))
