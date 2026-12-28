XtXi <- vcov(fit_big) / sigma(fit_big)^2
base_leverage <- function(X, XtXi) {
    rowSums((X %*% XtXi) * X)
}
fast_leverage <- function(D, XtXi) {
    design_products(D, V = XtXi, outputs = "diag_xvxt")$diag_xvxt
}

res <- bench::mark(
    hatvalues(fit_big),
    base_leverage(X, XtXi),
    fast_leverage(DX, XtXi),
    iterations = iters(5), check = close)
# XtX: the first call on a fresh design, and the repeated time (setup.R)
with_first(res, first_call(function(D) fast_leverage(D, XtXi), iterations = 5), row = 3L)
