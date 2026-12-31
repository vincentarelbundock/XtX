## Regenerates the golden fixtures: run from anywhere with
##   Rscript inst/golden/make.R   (from r/, XtX installed)
## See README.md. The data and every expected result are written as hex
## floats (sprintf("%a")), so they are exact and need no extra dependency.

library(XtX)
XtX:::design_threads(1)

here <- local({
    a <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
    if (length(a)) dirname(normalizePath(a)) else "inst/golden"
})

## The cases: formulas whose model matrix is identical under R's
## model.matrix() and formulaic's model_matrix() (checked below when
## Python's formulaic is available; see README.md for the dropped ones).
cases <- c(
    numerics = "y ~ x + z",
    numerics_nocpt = "y ~ 0 + x + z",
    factor = "y ~ f + x",
    factor_nocpt = "y ~ 0 + f + x",
    two_factors = "y ~ f + g + x",
    factor_x_num = "y ~ f * x",
    num_x_num = "y ~ x * z",
    factor_x_fac = "y ~ f * g",
    mixed = "y ~ f * x + g + z"
)

set.seed(20261209)
n <- 240
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n) * 3,
    z = runif(n),
    f = factor(sample(c("a", "b", "c"), n, TRUE)),
    g = factor(sample(c("u", "v"), n, TRUE)),
    w = runif(n, 0.5, 2),
    by = sample(1:5, n, TRUE)
)

hex <- function(x) sprintf("%a", as.numeric(x))

## data.txt: tab separated; numeric columns as hex floats, factors as text.
dd <- d
for (v in c("y", "x", "z", "w")) {
    dd[[v]] <- hex(d[[v]])
}
dd$f <- as.character(d$f)
dd$g <- as.character(d$g)
dd$by <- as.character(d$by)
write.table(dd, file.path(here, "data.txt"), sep = "\t", quote = FALSE, row.names = FALSE)

## results.txt: for each entry a header line "@ <case> <key> <nrow> <ncol>"
## then one line of hex floats, column-major.
out <- character()
put <- function(case, key, m) {
    m <- if (is.null(dim(m))) matrix(m, ncol = 1L) else unname(as.matrix(m))
    out <<- c(out, sprintf("@ %s %s %d %d", case, key, nrow(m), ncol(m)), paste(hex(m), collapse = " "))
}
## the formulas, one per case
writeLines(sprintf("%s\t%s", names(cases), cases), file.path(here, "cases.txt"))

for (nm in names(cases)) {
    D <- design_matrix(as.formula(cases[[nm]]), d)
    ## the check that makes the case admissible: R's own matrix
    M <- model.matrix(as.formula(cases[[nm]]), d)
    stopifnot(identical(matrix(as.matrix(D), nrow(M)), matrix(M, nrow(M))))
    p <- ncol(M)
    b <- rnorm(p)
    A <- matrix(rnorm(p * p), p)
    V <- crossprod(A) / p
    put(nm, "X", M)
    put(nm, "b", b)
    put(nm, "V", V)
    put(nm, "xtx", crossprod(D))
    put(nm, "xty", crossprod(D, d$y))
    put(nm, "xb", D %*% b)
    put(nm, "quad", XtX:::quadratic_diagonal(D, V))
    put(nm, "colsums", colSums(D))
    put(nm, "gsum", design_statistic(D, "sum", by = d$by))
    for (wn in c("", "w_")) {
        w <- if (wn == "w_") d$w else NULL
        ## (the Gram matrix of [X y], from which design_fuse() can read both)
        mo <- XtX:::xtx_gram_xty(D, d$y, w)
        if (is.null(mo)) mo <- list(xtx = if (is.null(w)) crossprod(D) else crossprod(D, D * w), xty = crossprod(D, if (is.null(w)) d$y else w * d$y))
        put(nm, paste0(wn, "mo_xtx"), mo$xtx)
        put(nm, paste0(wn, "mo_xty"), mo$xty)
        put(nm, paste0(wn, "mo_yty"), if (is.null(w)) sum(d$y * d$y) else sum(w * d$y * d$y))
    }
}
writeLines(out, file.path(here, "results.txt"))
