# Run in a fresh Rscript process using fastglm's xtx-backend checkout af8b2cc.
# Change just the adapter in this process. Neither installed package is edited.
library(XtX)
library(fastglm)
options(fastglm.backend = "xtx", xtx.threads = 1L)
fastglm_threads(1L)
original <- getFromNamespace(".xtx_ops", "fastglm")
plain <- original
idx <- which(vapply(as.list(body(plain)), identical, logical(1), quote(plan <- XtX::design_prepare(x))))
stopifnot(length(idx) == 1L)
body(plain)[[idx]] <- quote({
    options(audit.plain.called = TRUE)
    plan <- x
})
set.seed(88)
d <- data.frame(x = rnorm(5301), g = factor(sample(5, 5301, TRUE)))
D <- design_matrix(~ x * g, d)
for (fam in list(binomial(), poisson(), gaussian())) {
    y <- switch(fam$family, binomial = rbinom(nrow(d), 1, .4), poisson = rpois(nrow(d), 2),
                gaussian = rnorm(nrow(d)))
    fit <- function(adapter) {
        assignInNamespace(".xtx_ops", adapter, ns = "fastglm")
        fastglm::fastglm(D, y, family = fam, method = "llt", tol = 1e-10, covariance = "estimate")
    }
    prepared <- fit(original)
    options(audit.plain.called = FALSE)
    raw <- fit(plain)
    stopifnot(isTRUE(getOption("audit.plain.called")))
    b <- glm.fit(as.matrix(D), y, family = fam)$coefficients
    cat(fam$family, "max coefficient difference vs prepared and glm.fit",
        max(abs(coef(raw) - coef(prepared))), max(abs(coef(raw) - b)), "\n")
    stopifnot(raw$converged, prepared$converged,
              isTRUE(all.equal(coef(raw), coef(prepared))),
              isTRUE(all.equal(vcov(raw), vcov(prepared))),
              max(abs(coef(raw) - b)) < 1e-6)
}
suite <- Sys.getenv("FASTGLM_XTX_TEST")
if (nzchar(suite)) {
    options(audit.plain.called = FALSE)
    results <- testthat::test_file(suite, reporter = "summary", stop_on_failure = TRUE)
    stopifnot(isTRUE(getOption("audit.plain.called")))
    print(colSums(as.data.frame(results)[c("passed", "failed", "skipped", "error")]))
}
assignInNamespace(".xtx_ops", original, ns = "fastglm")
