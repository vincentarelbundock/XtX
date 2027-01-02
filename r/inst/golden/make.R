## Run Rscript inst/golden/make.R from r/. Keep these references
## independent of both XtX bindings. The caller needs only base R.
options(xtx.threads = 1L)

here <- local({
    a <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
    if (length(a)) dirname(normalizePath(a)) else "inst/golden"
})

## The cases: formulas whose model matrix is identical under R's
## model.matrix() and Formulaic's model_matrix(). Python verifies that
## the two constructions agree on the inputs to every reduction.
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
    M <- model.matrix(as.formula(cases[[nm]]), d)
    p <- ncol(M)
    b <- rnorm(p)
    A <- matrix(rnorm(p * p), p)
    V <- crossprod(A) / p
    put(nm, "X", M)
    put(nm, "b", b)
    put(nm, "V", V)
    put(nm, "xtx", crossprod(M))
    put(nm, "xty", crossprod(M, d$y))
    put(nm, "xb", M %*% b)
    put(nm, "quad", rowSums((M %*% V) * M))
    put(nm, "colsums", colSums(M))
    put(nm, "gsum", rowsum(M, d$by))
    for (wn in c("", "w_")) {
        w <- if (wn == "w_") d$w else 1
        put(nm, paste0(wn, "mo_xtx"), crossprod(M, w * M))
        put(nm, paste0(wn, "mo_xty"), crossprod(M, w * d$y))
        put(nm, paste0(wn, "mo_yty"), sum(w * d$y * d$y))
    }
}
writeLines(out, file.path(here, "results.txt"))
