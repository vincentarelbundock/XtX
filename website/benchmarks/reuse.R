tt <- delete.response(terms(fit_big))
batch <- big[1:100, ]
base_model_matrix <- function(batch) {
    mf <- model.frame(tt, batch, xlev = fit_big$xlevels, na.action = na.pass)
    model.matrix(tt, mf, contrasts.arg = fit_big$contrasts)
}
fast_model_matrix <- function(batch) {
    as.matrix(design_matrix(spec_big, batch))
}

# two calls of each before timing, as in repeated use: bench measures memory
# on one run, which would otherwise include the fit, the plan and the set-up
# of the plan's fast path, which ends on its second application
for (i in 1:2) invisible(list(base_model_matrix(batch), fast_model_matrix(batch)))

bench::mark(
    base_model_matrix(batch),
    fast_model_matrix(batch),
    iterations = iters(200), check = same)
