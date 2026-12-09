# Each expression runs once before it is timed (bench measures memory on the
# first timed run), so that a plan is prepared, as in repeated use.
warm_mark <- function(...) {
    exprs <- eval(substitute(alist(...)))
    for (e in exprs) invisible(eval(e, parent.frame()))
    bench::mark(..., iterations = iters(5), check = FALSE)
}
sfo <- y ~ x + f1 * f2
marks <- list(
    "Predictions on new data" = warm_mark(
        predict(fit_big, big),
        drop(design_matrix(spec_big, big) %*% coef(fit_big))),
    "Standard errors of predictions" = warm_mark(
        predict(fit_big, big, se.fit = TRUE)$se.fit,
        sqrt(quadratic_diagonal(design_matrix(spec_big, big), vcov(fit_big)))),
    "Sparse model matrix (vs. Matrix::sparse.model.matrix())" = warm_mark(
        Matrix::sparse.model.matrix(sfo, big),
        as(design_matrix(sfo, big), "CsparseMatrix")),
    # Both solve the normal equations: xtx's qr() is the Cholesky factor of
    # X'X (with lm()'s pivoting and a refinement step), so base R does the
    # same on the dense matrix, rather than lm(), which runs a Householder QR
    # and computes residuals, effects and the model frame as well.
    "Least squares coefficients" = warm_mark(
        { X <- model.matrix(fo, big); drop(solve(crossprod(X), crossprod(X, big$y))) },
        qr.coef(qr(design_matrix(fo, big)), big$y)))
cell <- function(m, i) paste0(format(m$median[i]), ", ", format(m$mem_alloc[i]))
data.frame(
    Task = names(marks),
    "Base R" = sapply(marks, cell, i = 1),
    "xtx" = sapply(marks, cell, i = 2),
    check.names = FALSE)
