library(xtx.fit)
# Every fitter at its package defaults: the options that setup.R sets for
# xtx (its na.omit-copy shortcut off, deduplication off) back to theirs
# (setup.R sets them for the matrix operations, to build the model frame
# exactly as model.matrix() does; here that copy would be a cost that
# lm_xtx() and glm_xtx() do not pay in use, as fixest does not).
options(xtx.skip_na_copy = NULL, xtx.dedup = NULL)
# lm_xtx() against lm() and other least squares fitters, each from the
# formula and the data (building its matrix inside the timed call), for two
# models: the model with factors of the setup (119 columns), ten numeric
# predictors (11 columns), and three of them interacting with a factor of 5
# levels (27 columns). A fitter that stops with an error is
# reported with its message (`note`). `matches` compares the coefficients with lm().
# (the numeric predictors and their response are drawn from a seed of their
# own: run.R sets the seed of setup.R again, whose first draws are big$y)
set.seed(2)
for (j in 1:10) big[[paste0("z", j)]] <- rnorm(nrow(big))
big$yz <- drop(as.matrix(big[paste0("z", 1:10)]) %*% seq(-1, 1, length.out = 10)) + rnorm(nrow(big))
fz <- reformulate(paste0("z", 1:10), "yz")
# (mixed: three numeric predictors interacting with a factor of 5 levels,
# and the seven others: 27 columns)
big$g <- factor(sample(c("a", "b", "c", "d", "e"), nrow(big), TRUE))
big$ym <- big$yz + (big$z1 + big$z2 - big$z3) * (as.integer(big$g) - 3) / 2
fm <- ym ~ (z1 + z2 + z3) * g + z4 + z5 + z6 + z7 + z8 + z9 + z10
models <- list("Factors (119 columns)" = fo, "10 numeric predictors" = fz,
               "Numeric x factor of 5 levels (27 columns)" = fm)
do.call(rbind, lapply(names(models), function(m) {
    f <- models[[m]]
    y <- big[[all.vars(f)[1L]]]
    fits <- list(
        "lm()"               = function() coef(lm(f, big)),
        "lm_xtx()"           = function() coef(lm_xtx(f, big)),
        ".lm.fit()"          = function() .lm.fit(model.matrix(f, big), y)$coefficients,
        "RcppArmadillo"      = function() drop(RcppArmadillo::fastLmPure(model.matrix(f, big), y)$coefficients),
        "RcppEigen QR"       = function() RcppEigen::fastLmPure(model.matrix(f, big), y, method = 0L)$coefficients,
        "RcppEigen Cholesky" = function() RcppEigen::fastLmPure(model.matrix(f, big), y, method = 2L)$coefficients,
        "speedglm"           = function() coef(do.call(speedglm::speedlm, list(f, big))),
        "MatrixModels"       = function() MatrixModels::glm4(f, data = big, sparse = TRUE)@pred@coef,
        "fixest"             = function() coef(fixest::feols(f, big, notes = FALSE, warn = FALSE)))
    ref <- fits[[1L]]()
    do.call(rbind, lapply(names(fits), function(k) {
        ## (a fitter that stops with an error on this model is reported as such)
        out <- tryCatch(fits[[k]](), error = function(e) e)
        if (inherits(out, "error"))
            return(data.frame(model = m, expression = k, min = NA, median = NA, mem_alloc = NA,
                              matches = NA, note = conditionMessage(out)))
        b <- bench::mark(fits[[k]](), iterations = iters(10), check = FALSE)
        data.frame(model = m, expression = k, min = format(b$min), median = format(b$median),
                   mem_alloc = format(b$mem_alloc), matches = close(out, ref), note = NA)
    }))
}))
