# One bootstrap replicate, on the model with factors of setup.R, each model
# fitted once before timing: a linear model of y and a Poisson model of a
# count response k. For each, the model fitted to the resampled rows, update()
# of the base R fit with the resample as counts (weights), the base R fitter
# on the prebuilt dense matrix with the counts, and update() of the xtx.fit
# fit with the counts, which reuses its design. The four give the same
# coefficients (the Poisson ones to the accuracy of the convergence rule).
library(xtx.fit)
big$k <- rpois(n, exp(0.5 + 0.2 * big$x))
idx <- sample(n, n, replace = TRUE)
big$counts <- tabulate(idx, n)   # a column, so that lm() and glm() find it
counts <- big$counts
fk <- k ~ x * f1 + f2
fit_lm <- lm(fo, big)
fit_lmx <- lm_xtx(fo, big)
fit_glm <- glm(fk, poisson, big)
fit_glmx <- glm_xtx(fk, poisson, big)
near <- function(a, b) isTRUE(all.equal(flat(a), flat(b), tolerance = 1e-6))
res <- function(model, b) data.frame(model = model, expression = names(b$expression),
                                     min = format(b$min), median = format(b$median), mem_alloc = format(b$mem_alloc))
rbind(
    res("Linear model", bench::mark(
        "Refit on resampled rows" = coef(lm(fo, big[idx, ])),
        "update(lm(), weights)" = coef(update(fit_lm, weights = counts)),
        "lm.wfit(X, y, weights)" = lm.wfit(X, big$y, counts)$coefficients,
        "update(lm_xtx(), weights)" = coef(update(fit_lmx, weights = counts)),
        iterations = iters(5), check = close)),
    res("Poisson model", bench::mark(
        "Refit on resampled rows" = coef(glm(fk, poisson, big[idx, ])),
        "update(glm(), weights)" = coef(update(fit_glm, weights = counts)),
        "glm.fit(X, k, weights)" = glm.fit(X, big$k, counts, family = poisson())$coefficients,
        "update(glm_xtx(), weights)" = coef(update(fit_glmx, weights = counts)),
        iterations = iters(3), check = near)))
