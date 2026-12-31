dup <- data.frame(
    f1 = factor(sample.int(50, n, TRUE)),
    f3 = factor(sample.int(5, n, TRUE)),
    f2 = factor(sample.int(20, n, TRUE)))
pd <- design_matrix(~ f1 * f3 + f2, dup, contrasts.arg = list(f1 = "contr.sum", f3 = "contr.sum"))
## the Jacobian of the difference in predictions of a linear model with
## f3 at its first and second level: rows repeat with f1 and f2
lev <- levels(dup$f3)
D1 <- design_matrix(pd, transform(dup, f3 = factor(lev[1], lev)))
D0 <- design_matrix(pd, transform(dup, f3 = factor(lev[2], lev)))
B <- matrix(rnorm(ncol(D1) * 3L), ncol(D1))

compare_predictions <- function(mode, J = D1 - D0) {
    op <- options(xtx.dedup = mode)
    on.exit(options(op))
    J %*% B
}
J_cached <- D1 - D0
invisible(compare_predictions(TRUE, J_cached))
bench::mark(
    "every row"              = compare_predictions(FALSE),
    "grouped, first call"    = compare_predictions(TRUE),
    "grouped, groups cached" = compare_predictions(TRUE, J_cached),
    iterations = iters(5), check = same)
