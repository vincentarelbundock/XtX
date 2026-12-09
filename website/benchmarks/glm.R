library(xtx.fit)
# Every fitter at its package defaults: the options that setup.R sets for
# XtX (its na.omit-copy shortcut off, deduplication off) back to theirs
# (setup.R sets them for the matrix operations, to build the model frame
# exactly as model.matrix() does; here that copy would be a cost that
# lm_xtx() and glm_xtx() do not pay in use, as fixest does not).
options(xtx.skip_na_copy = NULL, xtx.dedup = NULL)
# glm_xtx() against glm() and other GLM fitters, a logistic regression from
# the formula and the data (building the matrix inside the timed call when
# the fitter takes one), for three models: the model with factors of the
# setup (119 columns), ten numeric predictors (11 columns), and three of
# them interacting with a factor of 5 levels (27 columns). `matches`
# compares the coefficients with glm() to 1e-6: glm() stops when the
# deviance changes by less than 1e-8 relatively, which leaves its
# coefficients about 1e-8 from the solution (fitters that iterate further
# agree with each other to 1e-13, and differ from glm() by that much).
big$yb <- as.integer(big$y + big$x > 0)
# (the numeric predictors and their response are drawn from a seed of their
# own: run.R sets the seed of setup.R again, whose first draws are big$y)
set.seed(2)
for (j in 1:10) big[[paste0("z", j)]] <- rnorm(nrow(big))
eta <- drop(as.matrix(big[paste0("z", 1:10)]) %*% seq(-0.5, 0.5, length.out = 10))
big$zb <- rbinom(nrow(big), 1, plogis(eta))
# (mixed: three numeric predictors interacting with a factor of 5 levels,
# and the seven others: 27 columns)
big$g <- factor(sample(c("a", "b", "c", "d", "e"), nrow(big), TRUE))
big$mb <- rbinom(nrow(big), 1, plogis(eta + (big$z1 + big$z2 - big$z3) * (as.integer(big$g) - 3) / 4))
models <- list("Factors (119 columns)" = yb ~ x * f1 + f2,
               "10 numeric predictors" = reformulate(paste0("z", 1:10), "zb"),
               "Numeric x factor of 5 levels (27 columns)" = mb ~ (z1 + z2 + z3) * g + z4 + z5 + z6 + z7 + z8 + z9 + z10)
do.call(rbind, lapply(names(models), function(m) {
    f <- models[[m]]
    y <- big[[all.vars(f)[1L]]]
    fits <- list(
        "glm()"        = function() coef(glm(f, binomial, big)),
        "glm_xtx()"    = function() coef(glm_xtx(f, binomial, big)),
        "fastglm"      = function() coef(fastglm::fastglm(model.matrix(f, big), y, family = binomial())),
        "speedglm"     = function() coef(do.call(speedglm::speedglm, list(f, big, family = binomial()))),
        "MatrixModels" = function() MatrixModels::glm4(f, family = binomial, data = big, sparse = TRUE)@pred@coef,
        "fixest"       = function() coef(fixest::feglm(f, big, family = binomial, notes = FALSE, warn = FALSE)),
        "biglm"        = function() coef(do.call(biglm::bigglm, list(f, big, family = binomial(), chunksize = nrow(big), maxit = 25))))
    ref <- fits[[1L]]()
    do.call(rbind, lapply(names(fits), function(k) {
        ## (a fitter that stops with an error on this model is reported as such)
        out <- tryCatch(fits[[k]](), error = function(e) e)
        if (inherits(out, "error"))
            return(data.frame(model = m, expression = k, min = NA, median = NA, mem_alloc = NA,
                              matches = NA, note = conditionMessage(out)))
        b <- bench::mark(fits[[k]](), iterations = iters(5), check = FALSE)
        data.frame(model = m, expression = k, min = format(b$min), median = format(b$median),
                   mem_alloc = format(b$mem_alloc), matches = isTRUE(all.equal(flat(out), flat(ref), tolerance = 1e-6)), note = NA)
    }))
}))
