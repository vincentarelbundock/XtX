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
Vd <- diag(ncol(D1))

quad <- function(mode, J = D1 - D0) {
    op <- options(xtx.dedup = mode)
    on.exit(options(op))
    design_products(J, V = Vd, outputs = "diag_xvxt")$diag_xvxt
}
J_cached <- D1 - D0
invisible(quad("auto", J_cached))
bench::mark(
    "every row"              = quad(FALSE),
    "grouped, first call"    = quad("auto"),
    "grouped, groups cached" = quad("auto", J_cached),
    iterations = iters(5), check = same)
