# Each expression runs once before it is timed (bench measures memory on the
# first timed run), so that a plan is prepared, as in repeated use.
warm_mark <- function(...) {
    exprs <- eval(substitute(alist(...)))
    for (e in exprs) invisible(eval(e, parent.frame()))
    bench::mark(..., iterations = iters(5), check = FALSE)
}
big_na <- big
big_na$x3[sample(nrow(big), nrow(big) %/% 20)] <- NA
marks <- list(
    "Predictions on new data" = warm_mark(
        predict(fit_big, big),
        drop(design_matrix(spec_big, big) %*% coef(fit_big))),
    "Standard errors of predictions" = warm_mark(
        predict(fit_big, big, se.fit = TRUE)$se.fit,
        sqrt(quadratic_diagonal(design_matrix(spec_big, big), vcov(fit_big)))),
    "Sparse model matrix (vs. Matrix::sparse.model.matrix())" = warm_mark(
        Matrix::sparse.model.matrix(fo, big),
        as(design_matrix(fo, big), "CsparseMatrix")),
    # Both solve the normal equations: XtX's qr() is the Cholesky factor of
    # X'X (with lm()'s pivoting and a refinement step), so base R does the
    # same on the dense matrix, rather than lm(), which runs a Householder QR
    # and computes residuals, effects and the model frame as well.
    "Least squares coefficients" = warm_mark(
        { X <- model.matrix(fo, big); drop(solve(crossprod(X), crossprod(X, big$y))) },
        qr.coef(qr(design_matrix(fo, big)), big$y)),
    # The same with 5% of the rows missing x3: model.frame() drops them, so
    # XtX subsets the data as base R does (with no missing value, it skips
    # the copy that na.omit() makes of the whole frame).
    "Least squares coefficients, with missing values" = warm_mark(
        { mf <- model.frame(fo, big_na); X <- model.matrix(attr(mf, "terms"), mf)
          drop(solve(crossprod(X), crossprod(X, model.response(mf)))) },
        { D <- design_matrix(fo, big_na); qr.coef(qr(D), with(D, y)) }))
cell <- function(m, i) paste0(format(m$median[i]), ", ", format(m$mem_alloc[i]))
data.frame(
    Task = names(marks),
    "Base R" = sapply(marks, cell, i = 1),
    "XtX" = sapply(marks, cell, i = 2),
    check.names = FALSE)
