# fit the model and prepare its plan before timing: bench measures memory on
# one run, which would otherwise include them
invisible(list(fit_big, spec_big))

base_predict_se <- function(fit, newdata) {
    predict(fit, newdata, se.fit = TRUE)$se.fit
}
fast_predict_se <- function(fit, newdata, spec) {
    D <- design_matrix(spec, newdata)
    sqrt(design_products(D, V = vcov(fit), outputs = "diag_xvxt")$diag_xvxt)
}

bench::mark(
    base_predict_se(fit_big, big),
    fast_predict_se(fit_big, big, spec_big),
    iterations = iters(5), check = close)
