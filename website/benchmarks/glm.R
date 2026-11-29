library(xtx.fit)
# Two logistic regressions: the model with factors of the setup (119
# columns), and ten numeric predictors (11 columns)
for (j in 1:10) big[[paste0("z", j)]] <- rnorm(nrow(big))
big$yb <- as.integer(big$y + big$x > 0)
big$zb <- as.integer(big$y + big$z1 - big$z2 > 0)
models <- list("Factors (119 columns)" = yb ~ x * f1 + f2,
               "10 numeric predictors" = reformulate(paste0("z", 1:10), "zb"))
do.call(rbind, lapply(names(models), function(m) {
    f <- models[[m]]
    b <- bench::mark(
        "glm()"     = coef(glm(f, binomial, big)),
        "glm_xtx()" = coef(glm_xtx(f, binomial, big)),
        iterations = iters(5), check = close)
    data.frame(model = m, expression = format(b$expression), min = format(b$min),
               median = format(b$median), mem_alloc = format(b$mem_alloc))
}))
