library(xtx.fit)
# Two models: the model with factors of the setup (119 columns), and ten
# numeric predictors (11 columns)
for (j in 1:10) big[[paste0("z", j)]] <- rnorm(nrow(big))
fz <- reformulate(paste0("z", 1:10), "y")
models <- list("Factors (119 columns)" = fo, "10 numeric predictors" = fz)
do.call(rbind, lapply(names(models), function(m) {
    f <- models[[m]]
    b <- bench::mark(
        "lm()"     = coef(lm(f, big)),
        "lm_xtx()" = coef(lm_xtx(f, big)),
        iterations = iters(10), check = close)
    data.frame(model = m, expression = format(b$expression), min = format(b$min),
               median = format(b$median), mem_alloc = format(b$mem_alloc))
}))
